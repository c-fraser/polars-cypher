// Copyright 2026 c-fraser
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Binder, logical plan, join-order heuristic, and lowering to a *Polars* `LazyFrame`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::error::Error as StdError;
use std::fmt;

use polars::prelude::*;

use crate::Error;
use crate::cypher::{
    BinaryOp, Direction, Expr, Literal, MapLiteral, Pattern, PatternElement, Query, RelPattern,
    ReturnClause, Span, StringMatchOp, parse, render,
};
use crate::layout::{
    DST_COL, Graph, ID_COL, LABELS_COL, PropertySchema, PropertyType, SRC_COL, TYPE_COL,
};
use crate::query::BoundParameter;
/// Parse, bind, plan, then lower `cypher` for the [`Graph`].
///
/// Returns the [`LogicalPlan`] and the [`LazyFrame`].
pub fn plan_query(
    graph: &Graph,
    cypher: &str,
    params: &HashMap<String, BoundParameter>,
) -> Result<(LogicalPlan, LazyFrame), Error> {
    // convert the text to AST. `render` formats the message with a caret under the offending text
    let query = parse(cypher).map_err(|e| Error::new(render(&e.message, e.span, cypher)))?;
    // transform the AST into a logical plan. Binding is graph-aware but parameter-agnostic, so the
    // same logical plan would be valid for any parameter values
    let logical = bind(graph, &query, cypher).map_err(|e| match e.span {
        Some(span) => Error::new(render(&e.message, span, cypher)),
        None => Error::new(e.message),
    })?;
    // stage 3: logical plan to a lazy Polars query. Parameters are substituted here as literals
    let lf = lower(&logical, graph, params, cypher)?;
    Ok((logical, lf))
}

/// The operations between the bound query and its lowering to a *Polars* [`LazyFrame`].
// A logical plan is a tree whose leaves produce rows (scans) and whose inner nodes transform the
// rows of their `input` child. Reading it bottom-up gives the order of evaluation. For example,
// `MATCH (p:Person)-[:ACTED_IN]->(m:Movie) WHERE p.born < m.released RETURN p.name LIMIT 3` is
//
//   Slice { limit: 3 }
//     Project { p.name }
//       Filter { p.born < m.released }
//         Expand { p -[ACTED_IN]-> New(m:Movie) }
//           NodeScan { p:Person }
//
// Every operator outputs a "binding table": one row per partial match, one column per property
// of each variable bound so far
#[derive(Debug, Clone)]
pub enum LogicalPlan {
    /// The starting scan of a connected component of the pattern.
    NodeScan(NodeScan),
    /// A join across a relationship, from a bound node to the next.
    Expand(Expand),
    /// A cross (Cartesian) join with a disconnected pattern component.
    // e.g. `MATCH (a:A), (b:B)`, where nothing connects `a` and `b`, so every `a` pairs with
    // every `b`. Output size is the product of the inputs, which is why it's only used when needed
    CrossJoin {
        left: Box<LogicalPlan>,
        right: Box<LogicalPlan>,
    },
    /// A filter by a predicate spanning several variables.
    // a predicate like `a.x = b.y` can only run once both `a` and `b` are joined in, so it sits
    // above the whole join tree rather than on a scan
    Filter {
        input: Box<LogicalPlan>,
        predicate: Expr,
    },
    /// The `RETURN` items of a query without aggregates.
    Project {
        input: Box<LogicalPlan>,
        items: Vec<ProjectItem>,
        distinct: bool,
    },
    /// `items` includes both the implicit `GROUP BY` keys and the aggregate outputs, which is
    /// determined by each item's `ProjectExpr` variant.
    Aggregate {
        input: Box<LogicalPlan>,
        items: Vec<ProjectItem>,
        distinct: bool,
    },
    /// `ORDER BY` the `(column, ascending)` keys, then drop the `hidden` columns, which were
    /// projected only to sort by expressions that aren't returned.
    Sort {
        input: Box<LogicalPlan>,
        keys: Vec<(String, bool)>,
        hidden: Vec<String>,
    },
    /// `SKIP` and `LIMIT`, each a non-negative integer literal or parameter.
    Slice {
        input: Box<LogicalPlan>,
        skip: Option<Expr>,
        limit: Option<Expr>,
    },
}

/// A scan of the nodes bound to `var`, which starts a [`LogicalPlan::NodeScan`] or joins a new
/// node in through [`ExpandTarget::New`].
#[derive(Debug, Clone)]
pub struct NodeScan {
    pub var: String,
    // an empty list means every node, whatever its labels
    pub labels: Vec<String>,
    // the `WHERE` conjuncts that mention only `var`, applied right at the scan so fewer rows
    // flow into the joins above it (a "pushed down" predicate)
    pub filter: Option<Expr>,
}

/// A join from `from_var` across relationships of `rel_types` (any type if empty) to `to`.
// This is the graph-specific operator. Relationally it's two joins, the input rows to the
// relationship table on the `from_var` id, then the relationship table to the target node
#[derive(Debug, Clone)]
pub struct Expand {
    pub input: Box<LogicalPlan>,
    // already bound by `input`, so its id column exists to join on
    pub from_var: String,
    pub rel_var: String,
    pub rel_types: Vec<String>,
    // relative to `from_var`, so `Right` means the relationship points away from it
    pub direction: Direction,
    // the single-variable `WHERE` conjuncts on `rel_var`, pushed down like a node's
    pub rel_filter: Option<Expr>,
    pub to: ExpandTarget,
}

/// The node an [`Expand`] reaches.
#[derive(Debug, Clone)]
pub enum ExpandTarget {
    /// The relationship reaches a node variable not seen before in the plan.
    New(NodeScan),
    /// The relationship reaches a node variable already bound earlier (a cycle in the pattern),
    /// lowered as an equality filter instead of a fresh scan.
    // e.g. in `(a)-[:KNOWS]->(b)-[:KNOWS]->(a)`, the second relationship returns to `a`. Joining
    // another scan of `a` would bind a second, unrelated `a`, so instead the rows are kept only
    // where the relationship's far end equals the `a` already in the row
    Existing { var: String },
}

/// A projected output column, named by its `AS` alias, or else by its expression's text.
#[derive(Debug, Clone)]
pub struct ProjectItem {
    pub name: String,
    pub expr: ProjectExpr,
}

/// What a projected column computes.
// `RETURN` items are classified up front because each kind lowers very differently. A scalar is
// a per-row expression, an entity gathers many `var.prop` columns into one struct, and an
// aggregate collapses many rows into one per group
#[derive(Debug, Clone)]
pub enum ProjectExpr {
    /// An ordinary scalar expression.
    Scalar(Expr),
    /// The node or relationship entity as a struct column.
    Entity { var: String, kind: EntityKind },
    /// An aggregate function applied to `arg` (absent for `count(*)`).
    Aggregate {
        func: AggFunc,
        arg: Option<Expr>,
        distinct: bool,
    },
}

/// Whether a whole-entity [`ProjectExpr::Entity`] is a node or a relationship.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityKind {
    Node,
    Relationship,
}

/// An aggregate function in a [`ProjectExpr::Aggregate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggFunc {
    CountStar,
    Count,
    Sum,
    Avg,
    Min,
    Max,
    Collect,
}

/// Bind and plan the parsed `query` for the `graph`.
///
/// Resolves variables, labels, and relationship types per the [`Graph::manifest`], and names
/// unaliased `RETURN` items after their text in `source`. Splits `WHERE` into
/// conjuncts and orders joins starting from the most constrained node (see [`choose_start`]),
/// extending outward across the [`PatternGraph`]. A re-visited variable is treated as a cycle
/// (equality filter) rather than a new join.
fn bind(graph: &Graph, query: &Query, source: &str) -> Result<LogicalPlan, BindError> {
    // first flatten the comma-separated `MATCH` patterns into one graph of variables, since
    // `(a)-->(b), (b)-->(c)` describes the same shape as `(a)-->(b)-->(c)`
    let mut pg = PatternGraph::default();
    // inline property maps are conjuncts of `WHERE`, so they're checked and routed the same way
    let mut conjuncts: Vec<Expr> = Vec::new();
    for pattern in &query.patterns {
        collect_pattern(&mut pg, &mut conjuncts, pattern, source)?;
    }
    // so `MATCH (m {title: 'X'}) WHERE m.year > 2000` is now one predicate,
    // `m.title = 'X' AND m.year > 2000`, and the rest of planning only deals with `WHERE`
    conjuncts.extend(query.where_clause.clone());
    let where_clause = conjuncts.into_iter().reduce(and);
    // semantic checks: the parser accepts any identifier as a label or type, so this is the
    // first point where the query is validated against what the graph actually contains
    for (var, decl) in &pg.nodes {
        for label in &decl.labels {
            if graph.manifest().node_table(label).is_none() {
                return Err(BindError::new(
                    format!("unknown label `{label}` (on `{var}`)"),
                    decl.span,
                ));
            }
        }
    }
    for rel in &pg.rels {
        for ty in &rel.types {
            if graph.manifest().rel_table(ty).is_none() {
                return Err(BindError::new(
                    format!("unknown relationship type `{ty}`"),
                    rel.span,
                ));
            }
        }
    }

    let rel_vars: HashSet<String> = pg.rels.iter().map(|r| r.rel_var.clone()).collect();
    let node_vars: HashSet<String> = pg.nodes.iter().map(|(v, _)| v.clone()).collect();
    // every variable referenced in `WHERE` or `RETURN` must be introduced by `MATCH`, checked
    // here so the error points at the query text rather than surfacing as a missing column
    let items = query.return_clause.items.iter().map(|item| &item.expr);
    for expr in where_clause.iter().chain(items) {
        check_variables(expr, &pg)?;
    }

    // predicate pushdown: route each `WHERE` conjunct to the lowest point in the plan where all
    // of its variables are available. One-variable conjuncts go onto that variable's scan, the
    // rest are applied after all of the joins
    let (mut single_var_filters, rel_filters, leftover) =
        split_where(where_clause.as_ref(), &node_vars, &rel_vars);
    // join ordering: pick where to start and in what order to expand across the pattern. The
    // filters are passed `&mut` so each is consumed when it's attached to a scan
    let mut plan = build_join_tree(&pg, &mut single_var_filters, &rel_filters, graph)?;

    // the multi-variable conjuncts, now that every variable is joined in
    if let Some(extra) = leftover {
        plan = LogicalPlan::Filter {
            input: Box::new(plan),
            predicate: extra,
        };
    }

    // Cypher's MATCH semantics forbid one relationship from matching two pattern positions,
    // which plain joins don't enforce, so it's added as explicit filters
    plan = add_relationship_uniqueness_filters(plan, &pg);
    // finally stack the `RETURN` operators (project or aggregate, then sort, then slice) on top
    plan = apply_return(plan, &query.return_clause, &pg, source)?;
    Ok(plan)
}

/// A binding or planning failure, pointing at the offending construct in the query text.
#[derive(Debug, Clone)]
struct BindError {
    pub message: String,
    pub span: Option<Span>,
}

impl BindError {
    fn new(message: impl Into<String>, span: Span) -> Self {
        Self {
            message: message.into(),
            span: Some(span),
        }
    }

    fn unsupported(what: impl Into<String>, span: Span) -> Self {
        Self {
            message: format!("unsupported: {}", what.into()),
            span: Some(span),
        }
    }
}

impl fmt::Display for BindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl StdError for BindError {}

/// The connectivity graph for a query's `MATCH` patterns. Specifies node variables (merged across
/// repeated occurrences) and the relationships connecting them.
#[derive(Debug, Default)]
struct PatternGraph {
    /// Insertion-ordered for deterministic planning.
    pub nodes: Vec<(String, NodeDecl)>,
    pub rels: Vec<RelDecl>,
}

impl PatternGraph {
    pub fn node(&self, var: &str) -> Option<&NodeDecl> {
        self.nodes.iter().find(|(v, _)| v == var).map(|(_, d)| d)
    }

    pub fn node_mut(&mut self, var: &str) -> Option<&mut NodeDecl> {
        self.nodes
            .iter_mut()
            .find(|(v, _)| v == var)
            .map(|(_, d)| d)
    }

    /// Whether `var` is a node or relationship variable of the pattern.
    pub fn binds(&self, var: &str) -> bool {
        self.node(var).is_some() || self.rels.iter().any(|r| r.rel_var == var)
    }

    // node variable to the indexes (into `rels`) of the relationships touching it, in either
    // direction, so the join-tree walk can find a node's neighbors without scanning every
    // relationship each time
    pub fn adjacency(&self) -> HashMap<&str, Vec<usize>> {
        let mut adj: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, rel) in self.rels.iter().enumerate() {
            adj.entry(rel.left.as_str()).or_default().push(i);
            // a self-loop `(a)-->(a)` is listed once, since both of its ends are `a`
            if rel.right != rel.left {
                adj.entry(rel.right.as_str()).or_default().push(i);
            }
        }
        adj
    }
}

// a node variable of the pattern graph, with the union of the labels from all its occurrences
#[derive(Debug, Clone)]
struct NodeDecl {
    pub labels: Vec<String>,
    pub span: Span,
}

// an edge of the pattern graph. `left` and `right` are the endpoints as they appear in the text,
// and `direction` is relative to them, so `(a)<-[r]-(b)` is `left: a, right: b, Left`
#[derive(Debug, Clone)]
struct RelDecl {
    pub rel_var: String,
    // any of these types matches (`[:A|B]`), and an empty list matches every type
    pub types: Vec<String>,
    pub direction: Direction,
    pub left: String,
    pub right: String,
    pub span: Span,
}

// A pattern is parsed as a flat, alternating list, node, rel, node, rel, node. This walks it
// left to right, holding each relationship as "pending" until the node after it is seen, since a
// relationship needs both of its endpoints before it can be recorded
fn collect_pattern(
    pg: &mut PatternGraph,
    conjuncts: &mut Vec<Expr>,
    pattern: &Pattern,
    source: &str,
) -> Result<(), BindError> {
    let mut prev_var: Option<String> = None;
    // the relationship's variable and pattern, until the node after it is seen
    let mut pending_rel: Option<(String, &RelPattern)> = None;
    // seeded from what's already declared so names stay unique across comma-separated patterns
    let mut anon = pg.nodes.len() + pg.rels.len();
    // an anonymous `()` or `-->` still needs a name, because every entity becomes a set of
    // `var.prop` columns, and relationships need ids for the uniqueness filters. Every variable
    // the user wrote appears in the query text, so a name that doesn't can't clash with one
    let mut var_name = |variable: &Option<String>| match variable {
        Some(v) => v.clone(),
        None => loop {
            anon += 1;
            let name = format!("_anon{anon}");
            if !source.contains(&name) {
                break name;
            }
        },
    };

    for element in &pattern.elements {
        match element {
            PatternElement::Node(np) => {
                let var = var_name(&np.variable);
                let pending_var = pending_rel.as_ref().map(|(v, _)| v.as_str());
                if pending_var == Some(var.as_str()) || pg.rels.iter().any(|r| r.rel_var == var) {
                    return Err(BindError::new(
                        format!("`{var}` is already bound to a relationship"),
                        np.span,
                    ));
                }
                if let Some(map) = &np.properties {
                    conjuncts.extend(map_conjuncts(&var, map));
                }
                // a variable that appears again, like `b` in `(a)-->(b), (b)-->(c)`, is the same
                // node, so its labels are merged rather than declaring a second node
                upsert_node(pg, &var, &np.labels, np.span);

                // this node closes the relationship before it, if any
                if let Some((rel_var, rp)) = pending_rel.take() {
                    pg.rels.push(RelDecl {
                        rel_var,
                        types: rp.types.clone(),
                        direction: rp.direction,
                        left: prev_var
                            .clone()
                            .expect("relationship always follows a node"),
                        right: var.clone(),
                        span: rp.span,
                    });
                }
                prev_var = Some(var);
            }
            PatternElement::Relationship(rp) => {
                let var = var_name(&rp.variable);
                // a relationship can't be traversed twice, so its variable can only be bound once
                if pg.node(&var).is_some() || pg.rels.iter().any(|r| r.rel_var == var) {
                    return Err(BindError::new(format!("`{var}` is already bound"), rp.span));
                }
                if let Some(map) = &rp.properties {
                    conjuncts.extend(map_conjuncts(&var, map));
                }
                pending_rel = Some((var, rp));
            }
        }
    }
    Ok(())
}

/// The `var.key = value` equality per entry of an inline property map on `var`.
fn map_conjuncts<'a>(var: &'a str, map: &'a MapLiteral) -> impl Iterator<Item = Expr> + 'a {
    map.entries.iter().map(move |(key, value)| {
        let span = value.span();
        Expr::Binary {
            op: BinaryOp::Eq,
            lhs: Box::new(Expr::Property {
                base: Box::new(Expr::Variable(var.to_string(), span)),
                name: key.clone(),
                span,
            }),
            rhs: Box::new(value.clone()),
            span,
        }
    })
}

fn upsert_node(pg: &mut PatternGraph, var: &str, labels: &[String], span: Span) {
    if let Some(decl) = pg.node_mut(var) {
        for l in labels {
            if !decl.labels.contains(l) {
                decl.labels.push(l.clone());
            }
        }
    } else {
        pg.nodes.push((
            var.to_string(),
            NodeDecl {
                labels: labels.to_vec(),
                span,
            },
        ));
    }
}

/// Fail on the first variable in `expr` that the pattern doesn't bind.
fn check_variables(expr: &Expr, pg: &PatternGraph) -> Result<(), BindError> {
    let mut unknown = None;
    expr.visit(&mut |e| {
        if let Expr::Variable(name, span) = e
            && !pg.binds(name)
        {
            unknown.get_or_insert_with(|| (name.clone(), *span));
        }
    });
    match unknown {
        Some((name, span)) => Err(BindError::new(format!("unknown variable `{name}`"), span)),
        None => Ok(()),
    }
}

/// Split `WHERE` into conjuncts, organizing each by the set of pattern variables it references,
/// single-node-variable predicates, single-relationship-variable predicates, and everything else
/// (kept as one leftover filter applied after the whole pattern is bound).
fn split_where(
    where_clause: Option<&Expr>,
    node_vars: &HashSet<String>,
    rel_vars: &HashSet<String>,
) -> (VarFilters, VarFilters, Option<Expr>) {
    let mut node_conjuncts: HashMap<String, Vec<Expr>> = HashMap::new();
    let mut rel_conjuncts: HashMap<String, Vec<Expr>> = HashMap::new();
    let mut leftover: Vec<Expr> = Vec::new();

    // `a AND b AND c` can be split into independent filters because a row passes the whole
    // predicate only if it passes each part, so each part can run wherever is cheapest. `OR`
    // can't be split this way, so an `OR` stays whole as a single conjunct
    for conjunct in where_clause.map(flatten_and).unwrap_or_default() {
        // the variables a conjunct mentions decide the earliest point it can be evaluated
        let mut refs = HashSet::new();
        collect_variables(&conjunct, &mut refs);
        let refs: Vec<&String> = refs.iter().collect();
        let target = match refs.as_slice() {
            [v] if node_vars.contains(*v) => node_conjuncts.entry((*v).clone()).or_default(),
            [v] if rel_vars.contains(*v) => rel_conjuncts.entry((*v).clone()).or_default(),
            // two or more variables, like `a.x < b.y`, or none at all, like `$flag`
            _ => &mut leftover,
        };
        target.push(conjunct);
    }

    // several conjuncts on the same variable are re-joined with `AND` into one filter
    let conjoin = |conjuncts: HashMap<String, Vec<Expr>>| -> VarFilters {
        conjuncts
            .into_iter()
            .filter_map(|(var, exprs)| Some((var, exprs.into_iter().reduce(and)?)))
            .collect()
    };
    (
        conjoin(node_conjuncts),
        conjoin(rel_conjuncts),
        leftover.into_iter().reduce(and),
    )
}

/// Single-variable filters stored by variable name.
type VarFilters = HashMap<String, Expr>;

// `AND` parses as a binary tree, `(a AND b) AND c`, so this flattens it to the list `[a, b, c]`
fn flatten_and(expr: &Expr) -> Vec<Expr> {
    match expr {
        Expr::Binary {
            op: BinaryOp::And,
            lhs,
            rhs,
            ..
        } => {
            let mut out = flatten_and(lhs);
            out.extend(flatten_and(rhs));
            out
        }
        other => vec![other.clone()],
    }
}

fn collect_variables(expr: &Expr, out: &mut HashSet<String>) {
    expr.visit(&mut |e| {
        if let Expr::Variable(name, _) = e {
            out.insert(name.clone());
        }
    });
}

// the span covers both operands, so an error about the combined predicate highlights all of it
fn and(a: Expr, b: Expr) -> Expr {
    let span = a.span().to(b.span());
    Expr::Binary {
        op: BinaryOp::And,
        lhs: Box::new(a),
        rhs: Box::new(b),
        span,
    }
}

// Turns the pattern graph into a left-deep join tree, where every join has the plan so far on
// the left and one new table on the right. The order of joins doesn't change the result, but it
// greatly changes the cost, since every intermediate result is materialized as rows. Starting
// from a node with `{name: 'Keanu Reeves'}` and expanding outward keeps each intermediate result
// small, while starting from all 10M `Person`s would not. Real optimizers search many orders
// with cost estimates. This uses a cheap greedy heuristic instead, pick a good start, then walk
// the pattern breadth-first
fn build_join_tree(
    pg: &PatternGraph,
    single_var_filters: &mut HashMap<String, Expr>,
    rel_filters: &HashMap<String, Expr>,
    graph: &Graph,
) -> Result<LogicalPlan, BindError> {
    if pg.nodes.is_empty() {
        return Err(BindError {
            message: "MATCH has no patterns".to_string(),
            span: None,
        });
    }

    let adjacency = pg.adjacency();
    // node variables already in the plan, whose columns can be joined against
    let mut visited: HashSet<String> = HashSet::new();
    // node variables not yet in the plan. Any still left after a walk are in a part of the
    // pattern the walk couldn't reach (a disconnected component)
    let mut remaining: Vec<&str> = pg.nodes.iter().map(|(v, _)| v.as_str()).collect();
    let mut plan: Option<LogicalPlan> = None;

    // one iteration per connected component of the pattern. `MATCH (a)-->(b)` has one, while
    // `MATCH (a)-->(b), (c)` has two, which are cross joined at the end of the loop
    while !remaining.is_empty() {
        let start = choose_start(pg, &remaining, single_var_filters, graph.manifest());
        let start = start.to_string();
        visited.insert(start.clone());
        remaining.retain(|v| *v != start);

        // the leaf of this component's tree. `remove` hands the variable's filter to this scan
        // and leaves none behind, so it can't be applied twice
        let start_decl = pg.node(&start).expect("declared");
        let mut component = LogicalPlan::NodeScan(NodeScan {
            var: start.clone(),
            labels: start_decl.labels.clone(),
            filter: single_var_filters.remove(&start),
        });

        // breadth-first search outward from the start. It's the relationships that are tracked
        // as used, not the nodes, since every relationship must become exactly one `Expand`,
        // even one between two nodes that are both already visited (a cycle)
        let mut used_rels: HashSet<usize> = HashSet::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        queue.push_back(start.clone());

        while let Some(cur) = queue.pop_front() {
            let Some(rel_ids) = adjacency.get(cur.as_str()) else {
                continue;
            };
            for &ri in rel_ids {
                if used_rels.contains(&ri) {
                    continue;
                }
                let rel = &pg.rels[ri];
                // a relationship may be written either way round relative to the walk. In
                // `(a)<-[:R]-(b)` reached from `b`, we traverse from `b` (the right) to `a`
                let (from, to) = if rel.left == cur {
                    (rel.left.clone(), rel.right.clone())
                } else {
                    (rel.right.clone(), rel.left.clone())
                };
                used_rels.insert(ri);

                // a fresh node is scanned and joined in, and queued so its own relationships are
                // expanded later. A node already in the plan is a cycle, closed by a filter
                let is_new = !visited.contains(&to);
                let target = if is_new {
                    visited.insert(to.clone());
                    remaining.retain(|v| *v != to);
                    queue.push_back(to.clone());
                    let to_decl = pg.node(&to).expect("declared");
                    ExpandTarget::New(NodeScan {
                        var: to.clone(),
                        labels: to_decl.labels.clone(),
                        filter: single_var_filters.remove(&to),
                    })
                } else {
                    ExpandTarget::Existing { var: to.clone() }
                };

                // direction is stored as written, relative to `left`, but `Expand` needs it
                // relative to `from`. `(a)-[:R]->(b)` traversed from `b` is `b <-[:R]- a`
                let effective_direction = if from == rel.left {
                    rel.direction
                } else {
                    flip(rel.direction)
                };

                // `get` rather than `remove`, since `rel_filters` is only read here, and each
                // relationship is expanded exactly once anyway
                let rel_filter = rel_filters.get(&rel.rel_var).cloned();

                // wrap the plan so far as the input of a new `Expand`, growing the tree upward
                component = LogicalPlan::Expand(Expand {
                    input: Box::new(component),
                    from_var: from,
                    rel_var: rel.rel_var.clone(),
                    rel_types: rel.types.clone(),
                    direction: effective_direction,
                    rel_filter,
                    to: target,
                });
            }
        }

        // the walk has reached everything connected to `start`. If anything is still left,
        // it's unconnected, so the next iteration plans it and it's paired with every row so far
        plan = Some(match plan {
            None => component,
            Some(existing) => LogicalPlan::CrossJoin {
                left: Box::new(existing),
                right: Box::new(component),
            },
        });
    }

    Ok(plan.expect("at least one component"))
}

/// Choose the next start variable among `candidates`. Prefers one with an equality predicate,
/// then the smallest table by estimated row count, otherwise the first encountered.
fn choose_start<'a>(
    graph: &PatternGraph,
    candidates: &[&'a str],
    filters: &HashMap<String, Expr>,
    manifest: &crate::layout::Manifest,
) -> &'a str {
    // an equality like `name = 'Keanu Reeves'` usually matches a handful of rows, making it the
    // most selective start without any statistics. This is a guess, since `born = 1964` may
    // match more than a range on a small table would, but it's right for typical lookups
    if let Some(v) = candidates
        .iter()
        .find(|v| filters.get(**v).is_some_and(has_equality))
    {
        return v;
    }
    // otherwise the smallest table, using the row counts recorded in the manifest at write time
    // (cheap, basic table statistics). `min_by_key` keeps the first of equal minimums, so ties go
    // to the variable written first, which keeps plans deterministic
    candidates
        .iter()
        .min_by_key(|v| {
            let labels = graph.node(v).map(|d| d.labels.as_slice()).unwrap_or(&[]);
            estimated_row_count(manifest, labels)
        })
        .copied()
        .unwrap_or(candidates[0])
}

/// Does `expr` contain a top-level equality comparison (through `AND`)? Used to detect whether a
/// variable has an equality predicate for the join-order heuristic.
fn has_equality(expr: &Expr) -> bool {
    // an `OR` isn't searched, since `a = 1 OR a > 0` may match nearly everything
    match expr {
        Expr::Binary {
            op: BinaryOp::Eq, ..
        } => true,
        Expr::Binary {
            op: BinaryOp::And,
            lhs,
            rhs,
            ..
        } => has_equality(lhs) || has_equality(rhs),
        _ => false,
    }
}

/// Estimate a node variable's scan size from the `manifest`, for the join-order heuristic. An
/// unlabeled variable is estimated as the sum of every node table (it scans all of them).
fn estimated_row_count(manifest: &crate::layout::Manifest, labels: &[String]) -> u64 {
    if labels.is_empty() {
        return manifest.nodes.iter().map(|t| t.row_count).sum();
    }
    // `(n:A:B)` is the intersection of `A` and `B`, so it's at most the smaller table
    labels
        .iter()
        .filter_map(|label| manifest.node_table(label).map(|t| t.row_count))
        .min()
        .unwrap_or(u64::MAX)
}

/// Reverse a relationship direction, used when a relationship is traversed from its textual right
/// endpoint toward its left one.
fn flip(direction: Direction) -> Direction {
    match direction {
        Direction::Left => Direction::Right,
        Direction::Right => Direction::Left,
        Direction::Undirected => Direction::Undirected,
    }
}

/// Add [`ID_COL`] inequality filters between every pair of relationship variables that could
/// bind to the same underlying relationship (their type sets overlap, or either is unrestricted).
// In Cypher, one `MATCH` never uses the same relationship twice (called "relationship
// isomorphism"). E.g. `(a)-[:KNOWS]-(b)-[:KNOWS]-(c)` mustn't walk a single KNOWS edge there and
// straight back, making `c = a`. Joins have no such notion, so it's enforced by requiring that
// the ids of each pair of relationship variables differ. Nodes may repeat, so they need no filter
fn add_relationship_uniqueness_filters(plan: LogicalPlan, pg: &PatternGraph) -> LogicalPlan {
    let rels = &pg.rels;
    let mut inequalities = Vec::new();
    // every unordered pair, so n relationships yield up to n * (n - 1) / 2 inequalities
    for i in 0..rels.len() {
        for j in (i + 1)..rels.len() {
            let (a, b) = (&rels[i], &rels[j]);
            // when two relationships can't share a type, they can't be the same relationship, so
            // the filter would never remove a row and is skipped
            let overlap = a.types.is_empty()
                || b.types.is_empty()
                || a.types.iter().any(|t| b.types.contains(t));
            if !overlap {
                continue;
            }
            // built as AST (`a._id <> b._id`) rather than as a Polars expression, so it's lowered
            // like any user-written predicate
            let span = a.span.to(b.span);
            let id = |var: &str| {
                Box::new(Expr::Property {
                    base: Box::new(Expr::Variable(var.to_string(), span)),
                    name: ID_COL.to_string(),
                    span,
                })
            };
            inequalities.push(Expr::Binary {
                op: BinaryOp::Ne,
                lhs: id(&a.rel_var),
                rhs: id(&b.rel_var),
                span,
            });
        }
    }
    match inequalities.into_iter().reduce(and) {
        Some(predicate) => LogicalPlan::Filter {
            input: Box::new(plan),
            predicate,
        },
        None => plan,
    }
}

// The operators stack in the same order SQL evaluates its clauses: project or aggregate (SELECT,
// GROUP BY), then sort (ORDER BY), then slice (OFFSET, LIMIT). Sorting must come before slicing,
// or `LIMIT 3` would take three arbitrary rows and then sort them
fn apply_return(
    plan: LogicalPlan,
    ret: &ReturnClause,
    pg: &PatternGraph,
    source: &str,
) -> Result<LogicalPlan, BindError> {
    let mut items = Vec::new();
    for item in &ret.items {
        // as in Neo4j, an unaliased column is named after the item's text
        let name = match &item.alias {
            Some(alias) => alias.clone(),
            None => source[item.span.start..item.span.end].to_string(),
        };
        let expr = classify_return_expr(&item.expr, pg)?;
        items.push(ProjectItem { name, expr });
    }
    // Cypher has no `GROUP BY`. Instead, a single aggregate anywhere in `RETURN` turns every
    // non-aggregate item into a grouping key, so `RETURN p.name, count(*)` counts per name
    let is_aggregate = items
        .iter()
        .any(|item| matches!(item.expr, ProjectExpr::Aggregate { .. }));
    // only top-level aggregates are recognized, so `count(*) + 1` would otherwise be treated as
    // a grouping key containing an aggregate, which can't be evaluated per row
    if is_aggregate {
        for item in &items {
            if let ProjectExpr::Scalar(e) = &item.expr
                && contains_aggregate_call(e)
            {
                return Err(BindError::unsupported(
                    "aggregate functions nested inside another expression",
                    e.span(),
                ));
            }
        }
    }

    // `Sort` runs after `Project`, when only the projected columns remain, so every sort key must
    // be (or be made into) one of those columns
    let mut keys = Vec::new();
    let mut hidden = Vec::new();
    for (i, order_item) in ret.order_by.iter().enumerate() {
        let name = match resolve_order_target(&order_item.expr, &items, pg)? {
            // already returned, e.g. `RETURN p.name AS n ORDER BY n` or `... ORDER BY p.name`
            Some(name) => name,
            // project an expression that isn't returned as a hidden column to sort by. This is
            // only sound when each output row comes from exactly one input row. After
            // aggregation or `DISTINCT` has merged rows, an un-returned value like `p.born` may
            // differ between the merged rows, so which one to sort by is ambiguous
            None if !is_aggregate && !ret.distinct => {
                check_variables(&order_item.expr, pg)?;
                let expr = classify_return_expr(&order_item.expr, pg)?;
                if matches!(expr, ProjectExpr::Aggregate { .. }) {
                    return Err(BindError::unsupported(
                        "ORDER BY an aggregate that isn't returned",
                        order_item.span,
                    ));
                }
                let name = format!("_order{i}");
                items.push(ProjectItem {
                    name: name.clone(),
                    expr,
                });
                hidden.push(name.clone());
                name
            }
            None => {
                return Err(BindError::unsupported(
                    "ORDER BY an expression that isn't returned, with DISTINCT or aggregates",
                    order_item.span,
                ));
            }
        };
        keys.push((name, order_item.ascending));
    }

    // each step below wraps the previous plan, so the last one added is the root of the tree
    let input = Box::new(plan);
    let distinct = ret.distinct;
    let mut plan = if is_aggregate {
        LogicalPlan::Aggregate {
            input,
            items,
            distinct,
        }
    } else {
        LogicalPlan::Project {
            input,
            items,
            distinct,
        }
    };
    if !keys.is_empty() {
        plan = LogicalPlan::Sort {
            input: Box::new(plan),
            keys,
            hidden,
        };
    }
    if ret.skip.is_some() || ret.limit.is_some() {
        plan = LogicalPlan::Slice {
            input: Box::new(plan),
            skip: ret.skip.clone(),
            limit: ret.limit.clone(),
        };
    }
    Ok(plan)
}

fn classify_return_expr(expr: &Expr, pg: &PatternGraph) -> Result<ProjectExpr, BindError> {
    // a bare variable, `RETURN n`, means the whole node or relationship, not a single value
    if let Expr::Variable(name, _) = expr {
        let kind = if pg.node(name).is_some() {
            EntityKind::Node
        } else {
            EntityKind::Relationship
        };
        return Ok(ProjectExpr::Entity {
            var: name.clone(),
            kind,
        });
    }
    if let Expr::CountStar(_) = expr {
        return Ok(ProjectExpr::Aggregate {
            func: AggFunc::CountStar,
            arg: None,
            distinct: false,
        });
    }
    if let Expr::FunctionCall {
        name,
        args,
        distinct,
        span,
    } = expr
        && let Some(func) = agg_func(name)
    {
        if args.len() != 1 {
            return Err(BindError::unsupported(
                format!("`{name}` takes exactly one argument"),
                *span,
            ));
        }
        return Ok(ProjectExpr::Aggregate {
            func,
            arg: Some(args[0].clone()),
            distinct: *distinct,
        });
    }
    // everything else is evaluated row by row
    Ok(ProjectExpr::Scalar(expr.clone()))
}

fn agg_func(name: &str) -> Option<AggFunc> {
    Some(match name.to_ascii_lowercase().as_str() {
        "count" => AggFunc::Count,
        "sum" => AggFunc::Sum,
        "avg" => AggFunc::Avg,
        "min" => AggFunc::Min,
        "max" => AggFunc::Max,
        "collect" => AggFunc::Collect,
        _ => return None,
    })
}

// searches the whole expression tree, unlike `classify_return_expr`, which only looks at the root
fn contains_aggregate_call(expr: &Expr) -> bool {
    let mut found = false;
    expr.visit(&mut |e| {
        found |= match e {
            Expr::CountStar(_) => true,
            Expr::FunctionCall { name, .. } => agg_func(name).is_some(),
            _ => false,
        }
    });
    found
}

/// The name of the `RETURN` item that `expr` sorts by: an alias, or an equal expression.
fn resolve_order_target(
    expr: &Expr,
    items: &[ProjectItem],
    pg: &PatternGraph,
) -> Result<Option<String>, BindError> {
    // an alias is checked first, so in `RETURN p.name AS p ORDER BY p` the `p` is the alias
    // rather than the pattern's `p`
    if let Expr::Variable(name, _) = expr
        && let Some(item) = items.iter().find(|i| &i.name == name)
    {
        return Ok(Some(item.name.clone()));
    }
    // otherwise compare structurally, so `ORDER BY p.born` reuses `RETURN p.born` rather than
    // computing the same value a second time
    let target = classify_return_expr(expr, pg)?;
    let item = items.iter().find(|item| match (&item.expr, &target) {
        (ProjectExpr::Scalar(a), ProjectExpr::Scalar(b)) => a.eq_ignoring_spans(b),
        (ProjectExpr::Entity { var: a, .. }, ProjectExpr::Entity { var: b, .. }) => a == b,
        (
            ProjectExpr::Aggregate {
                func: fa,
                arg: aa,
                distinct: da,
            },
            ProjectExpr::Aggregate {
                func: fb,
                arg: ab,
                distinct: db,
            },
        ) => {
            fa == fb
                && da == db
                && match (aa, ab) {
                    (Some(a), Some(b)) => a.eq_ignoring_spans(b),
                    (a, b) => a.is_none() && b.is_none(),
                }
        }
        _ => false,
    });
    Ok(item.map(|item| item.name.clone()))
}

/// Lower a [`LogicalPlan`] to a *Polars* [`LazyFrame`].
///
/// Internal columns are named `var.prop`, with `var.`[`ID_COL`] for identity. Relationship
/// endpoints are joined through temporary [`SRC_COL`] and [`DST_COL`] columns that never survive
/// past the [`LogicalPlan::Expand`] that consumes them.
fn lower(
    plan: &LogicalPlan,
    graph: &Graph,
    params: &HashMap<String, BoundParameter>,
    source: &str,
) -> Result<LazyFrame, Error> {
    let mut ctx = LowerCtx {
        graph,
        params,
        source,
        vars: HashMap::new(),
        label_vars: HashSet::new(),
    };
    // a pre-pass over the whole plan, because lowering a scan near the bottom of the tree can
    // depend on what's used near the top. E.g. whether a scan must also fetch each node's labels
    // depends on whether `labels(n)` appears in `RETURN`
    collect_vars(plan, &mut ctx);
    // then a recursive, bottom-up translation into one LazyFrame
    lower_plan(plan, &ctx)
}

// Read-only state shared by the whole lowering. It's filled in once by `collect_vars`, then only
// read, so lowering a subtree never depends on the order its siblings are lowered in
struct LowerCtx<'a> {
    graph: &'a Graph,
    params: &'a HashMap<String, BoundParameter>,
    /// The query text, to render errors with.
    source: &'a str,
    /// Every variable of the plan, with the tables it's scanned from.
    vars: HashMap<String, VarKind>,
    /// Node variables whose full label set is needed, as a [`LABELS_COL`] column.
    label_vars: HashSet<String>,
}

/// Whether a variable is a node or a relationship, and which tables it's scanned from.
enum VarKind {
    /// A node with all of `labels` (any node if empty).
    Node { labels: Vec<String> },
    /// A relationship of any of `types` (any type if empty).
    Relationship { types: Vec<String> },
}

impl<'a> LowerCtx<'a> {
    /// The properties of the tables scanned for `var`, deduplicated by name.
    // the manifest records every table's properties, so they're resolved without opening files
    fn properties(&self, var: &str) -> Vec<&'a PropertySchema> {
        let manifest = self.graph.manifest();
        let schemas: Vec<&'a [PropertySchema]> = match self.vars.get(var) {
            Some(VarKind::Node { labels }) => match labels.first() {
                // an unlabeled scan concatenates every node table
                None => manifest.nodes.iter().map(|t| t.schema.as_slice()).collect(),
                // a multi-label scan reads the first label's table, which has every property
                Some(label) => manifest
                    .node_table(label)
                    .map(|t| t.schema.as_slice())
                    .into_iter()
                    .collect(),
            },
            Some(VarKind::Relationship { types }) if types.is_empty() => manifest
                .relationships
                .iter()
                .map(|t| t.schema.as_slice())
                .collect(),
            Some(VarKind::Relationship { types }) => types
                .iter()
                .filter_map(|ty| manifest.rel_table(ty))
                .map(|t| t.schema.as_slice())
                .collect(),
            None => Vec::new(),
        };
        // several tables can share a property name (e.g. `name` on both `Person` and `Artist`),
        // and their concatenation has just one column for it
        let mut seen = HashSet::new();
        schemas
            .into_iter()
            .flatten()
            .filter(|p| seen.insert(p.name.as_str()))
            .collect()
    }

    fn entity_kind(&self, var: &str) -> Option<EntityKind> {
        match self.vars.get(var)? {
            VarKind::Node { .. } => Some(EntityKind::Node),
            VarKind::Relationship { .. } => Some(EntityKind::Relationship),
        }
    }

    /// Evaluate a `SKIP` or `LIMIT` expression, which must be a non-negative integer.
    fn row_count(&self, expr: &Expr) -> Result<i64, Error> {
        // evaluated here rather than as a Polars expression, since `slice` takes plain numbers
        let n = match expr {
            Expr::Literal(Literal::Int(n), _) => Some(*n),
            Expr::Parameter(name, _) => match self.params.get(name) {
                Some(BoundParameter::Int(n)) => Some(*n),
                _ => None,
            },
            _ => None,
        };
        n.filter(|n| *n >= 0).ok_or_else(|| {
            self.error(
                expr.span(),
                "SKIP and LIMIT must be a non-negative integer literal or parameter",
            )
        })
    }

    /// An error with `message`, pointing at `span` in the query text.
    fn error(&self, span: Span, message: impl AsRef<str>) -> Error {
        Error::new(render(message.as_ref(), span, self.source))
    }

    fn unsupported(&self, span: Span, what: impl AsRef<str>) -> Error {
        self.error(span, format!("unsupported: {}", what.as_ref()))
    }

    /// The `name` property of the tables scanned for `var`.
    fn property(&self, var: &str, name: &str) -> Option<&'a PropertySchema> {
        self.properties(var).into_iter().find(|p| p.name == name)
    }
}

/// Fill in the variable bookkeeping of `ctx` from `plan`.
fn collect_vars<'p>(plan: &'p LogicalPlan, ctx: &mut LowerCtx) {
    // the expressions found at this node, scanned at the end for `labels(var)` calls
    let mut exprs: Vec<&Expr> = Vec::new();
    let mut add_scan = |scan: &'p NodeScan, ctx: &mut LowerCtx| {
        let kind = VarKind::Node {
            labels: scan.labels.clone(),
        };
        ctx.vars.insert(scan.var.clone(), kind);
        exprs.extend(&scan.filter);
    };
    match plan {
        LogicalPlan::NodeScan(scan) => add_scan(scan, ctx),
        LogicalPlan::Expand(expand) => {
            collect_vars(&expand.input, ctx);
            let kind = VarKind::Relationship {
                types: expand.rel_types.clone(),
            };
            ctx.vars.insert(expand.rel_var.clone(), kind);
            if let ExpandTarget::New(scan) = &expand.to {
                add_scan(scan, ctx);
            }
            exprs.extend(&expand.rel_filter);
        }
        LogicalPlan::CrossJoin { left, right } => {
            collect_vars(left, ctx);
            collect_vars(right, ctx);
        }
        LogicalPlan::Filter { input, predicate } => {
            collect_vars(input, ctx);
            exprs.push(predicate);
        }
        LogicalPlan::Project { input, items, .. } | LogicalPlan::Aggregate { input, items, .. } => {
            collect_vars(input, ctx);
            for item in items {
                match &item.expr {
                    ProjectExpr::Scalar(e) => exprs.push(e),
                    // a returned node includes its labels, so its scan must fetch them, while a
                    // relationship's single type is already a column of its scan
                    ProjectExpr::Entity {
                        var,
                        kind: EntityKind::Node,
                    } => {
                        ctx.label_vars.insert(var.clone());
                    }
                    ProjectExpr::Entity { .. } => {}
                    // likewise `collect(n)` builds a list of node entities, labels included
                    ProjectExpr::Aggregate {
                        func: AggFunc::Collect,
                        arg: Some(Expr::Variable(var, _)),
                        ..
                    } => {
                        ctx.label_vars.insert(var.clone());
                    }
                    ProjectExpr::Aggregate { arg, .. } => exprs.extend(arg),
                }
            }
        }
        LogicalPlan::Sort { input, .. } | LogicalPlan::Slice { input, .. } => {
            collect_vars(input, ctx)
        }
    }
    // fetching labels costs a join against every node table, so it's only done for the
    // variables that need them
    for expr in exprs {
        expr.visit(&mut |e| {
            if let Expr::FunctionCall { name, args, .. } = e
                && name.eq_ignore_ascii_case("labels")
                && let [Expr::Variable(var, _)] = args.as_slice()
            {
                ctx.label_vars.insert(var.clone());
            }
        });
    }
}

// A recursive tree walk where each operator first lowers its input(s), then applies its own
// LazyFrame method to the result. It mirrors the plan's shape exactly, and all of the
// graph-specific work lives in a few helpers, `scan_node_var`, `lower_expand`, and `lower_expr`
fn lower_plan(plan: &LogicalPlan, ctx: &LowerCtx) -> Result<LazyFrame, Error> {
    match plan {
        LogicalPlan::NodeScan(scan) => lower_node_scan(scan, ctx),
        LogicalPlan::Expand(expand) => lower_expand(expand, ctx),
        LogicalPlan::CrossJoin { left, right } => {
            let l = lower_plan(left, ctx)?;
            let r = lower_plan(right, ctx)?;
            // no column clashes are possible, since the two sides bind disjoint variables
            Ok(l.cross_join(r, None))
        }
        LogicalPlan::Filter { input, predicate } => {
            let lf = lower_plan(input, ctx)?;
            let expr = lower_expr(predicate, ctx)?;
            // Polars' optimizer may still push this filter below joins when it can prove that's
            // safe, so the planner's placement is a starting point rather than final
            Ok(lf.filter(expr))
        }
        LogicalPlan::Project {
            input,
            items,
            distinct,
        } => {
            let lf = lower_plan(input, ctx)?;
            let exprs = items
                .iter()
                .map(|item| lower_project_item(item, ctx))
                .collect::<Result<Vec<_>, _>>()?;
            // `select` outputs only these columns, so every internal `var.prop` column not
            // returned is dropped here, and projection pushdown means unused ones are never read
            // from the Parquet files at all
            let lf = lf.select(exprs);
            Ok(if *distinct {
                // "stable" keeps the first occurrence in its original position, so `DISTINCT`
                // doesn't shuffle rows
                lf.unique_stable(None, UniqueKeepStrategy::First)
            } else {
                lf
            })
        }
        LogicalPlan::Aggregate {
            input,
            items,
            distinct,
        } => {
            let lf = lower_plan(input, ctx)?;
            // split the items into Polars' two halves of a grouped aggregation, the keys
            // (`group_by`) and the per-group reductions (`agg`)
            let mut group_exprs = Vec::new();
            let mut agg_exprs = Vec::new();
            for item in items {
                match &item.expr {
                    ProjectExpr::Aggregate {
                        func,
                        arg,
                        distinct: agg_distinct,
                    } => {
                        agg_exprs.push(lower_aggregate(
                            *func,
                            arg.as_ref(),
                            *agg_distinct,
                            &item.name,
                            ctx,
                        )?);
                    }
                    _ => group_exprs.push(lower_project_item(item, ctx)?),
                }
            }
            // with no keys, `RETURN count(*)` aggregates the whole table into a single row, which
            // `select` does when every expression is a reduction. Note `group_by` doesn't keep
            // the input order of groups, so only an `ORDER BY` gives a deterministic order
            let lf = if group_exprs.is_empty() {
                lf.select(agg_exprs)
            } else {
                lf.group_by(group_exprs).agg(agg_exprs)
            };
            Ok(if *distinct {
                lf.unique_stable(None, UniqueKeepStrategy::First)
            } else {
                lf
            })
        }
        LogicalPlan::Sort {
            input,
            keys,
            hidden,
        } => {
            let lf = lower_plan(input, ctx)?;
            let names: Vec<String> = keys.iter().map(|(n, _)| n.clone()).collect();
            let descending: Vec<bool> = keys.iter().map(|(_, asc)| !asc).collect();
            // as in Cypher, null sorts after every value, so last ascending and first descending
            let nulls_last: Vec<bool> = keys.iter().map(|(_, asc)| *asc).collect();
            let lf = lf.sort(
                names,
                SortMultipleOptions::default()
                    .with_order_descending_multi(descending)
                    .with_nulls_last_multi(nulls_last),
            );
            // the hidden `_order{i}` columns have done their job, so drop them from the output
            Ok(if hidden.is_empty() {
                lf
            } else {
                lf.select([all().exclude_cols(hidden.clone()).as_expr()])
            })
        }
        LogicalPlan::Slice { input, skip, limit } => {
            // Polars can push this slice into a sort below it, so `ORDER BY ... LIMIT k` only has
            // to keep the top k rows rather than fully sorting them all
            let lf = lower_plan(input, ctx)?;
            let offset = skip.as_ref().map(|e| ctx.row_count(e)).transpose()?;
            let len = limit.as_ref().map(|e| ctx.row_count(e)).transpose()?;
            // a limit beyond the index type's range can't truncate the rows anyway
            let len = len.map_or(IdxSize::MAX, |len| {
                IdxSize::try_from(len).unwrap_or(IdxSize::MAX)
            });
            Ok(lf.slice(offset.unwrap_or(0), len))
        }
    }
}

/// The internal column holding `var`'s `prop`.
// every entity's columns are prefixed with its variable, which is what lets many entities share
// one row. In `(a:Person)-->(b:Person)` both tables have `name`, as `a.name` and `b.name`
fn column(var: &str, prop: &str) -> String {
    format!("{var}.{prop}")
}

/// The internal column holding `var`'s [`ID_COL`].
fn id_column(var: &str) -> String {
    column(var, ID_COL)
}

/// The far end's id, between the two joins of an [`Expand`].
const TO_ID: &str = "__to_id";

// both a component's starting scan and an expand's new node are scanned this way
fn lower_node_scan(scan: &NodeScan, ctx: &LowerCtx) -> Result<LazyFrame, Error> {
    let lf = scan_node_var(ctx, &scan.var, &scan.labels)?;
    apply_optional_filter(lf, &scan.filter, ctx)
}

// The storage layout has one table per label, and a node with several labels has a row (with
// all its properties) in each of their tables. So the set of nodes with a given set of labels is
// an intersection of tables, and the set of all nodes is a union of them
fn scan_node_var(ctx: &LowerCtx, var: &str, labels: &[String]) -> Result<LazyFrame, Error> {
    let graph = ctx.graph;
    let lf = match labels {
        [] => {
            // every node table, including the unlabeled one
            let tables = &graph.manifest().nodes;
            if tables.is_empty() {
                return Err(Error::new("graph has no node tables"));
            }
            let frames = tables
                .iter()
                .map(|t| Ok(rename_node_columns(graph.scan(&t.file)?, var)))
                .collect::<Result<Vec<_>, Error>>()?;
            // "diagonal" stacks tables with different columns, filling a table's missing ones
            // with nulls, e.g. a `Movie` row gets a null `n.born`
            let combined = concat(
                frames,
                UnionArgs {
                    diagonal: true,
                    ..Default::default()
                },
            )
            .map_err(|e| Error::wrap("failed to concat node tables", e))?;
            // a node with two labels appears in two tables, but must only match once
            combined.unique_stable(Some(cols([id_column(var)])), UniqueKeepStrategy::First)
        }
        // the common case, a single table read as is
        [label] => rename_node_columns(graph.scan_node_table(label)?, var),
        // `(n:A:B)` takes `A`'s rows (which already hold every property) and keeps only those
        // whose id is also in `B`. A semi join is a filter by membership, so it never adds
        // columns or duplicates rows, unlike an inner join
        [base, rest @ ..] => {
            let mut lf = rename_node_columns(graph.scan_node_table(base)?, var);
            for other in rest {
                let probe = graph.scan_node_table(other)?.select([col(ID_COL)]);
                lf = lf.join(
                    probe,
                    [col(id_column(var))],
                    [col(ID_COL)],
                    JoinArgs::new(JoinType::Semi),
                );
            }
            lf
        }
    };
    // labels aren't stored as a column, only implied by which tables a node is in, so they're
    // only reconstructed when `collect_vars` found that the query needs them
    if ctx.label_vars.contains(var) {
        join_labels(lf, var, graph)
    } else {
        Ok(lf)
    }
}

// renames each column `prop` to `var.prop`, as `column` names it
fn rename_node_columns(lf: LazyFrame, var: &str) -> LazyFrame {
    lf.select([col("*").name().prefix(&format!("{var}."))])
}

/// Join the sorted list of every label of each node bound to `var`, as `var.`[`LABELS_COL`].
/// A node has a row in each of its labels' tables, so its labels are the tables with its id.
fn join_labels(lf: LazyFrame, var: &str, graph: &Graph) -> Result<LazyFrame, Error> {
    let id = id_column(var);
    let labels = column(var, LABELS_COL);
    // build an `(id, label)` row for every row of every node table, so a node in the `Actor` and
    // `Artist` tables yields `(7, "Actor")` and `(7, "Artist")`. Only the id column is read
    let frames = graph
        .manifest()
        .nodes
        .iter()
        .map(|table| {
            let label = match &table.label {
                Some(label) => lit(label.clone()),
                None => lit(NULL).cast(DataType::String),
            };
            let lf = graph.scan(&table.file)?;
            Ok(lf.select([col(ID_COL).alias(id.as_str()), label.alias(labels.as_str())]))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    // then group by id to gather each node's labels into a list, `(7, ["Actor", "Artist"])`,
    // sorted so the order doesn't depend on table order. The unlabeled table's null label leaves
    // its nodes with an empty list
    let lookup = concat(frames, UnionArgs::default())
        .map_err(|e| Error::wrap("failed to concat node labels", e))?
        .group_by([col(id.as_str())])
        .agg([col(labels.as_str())
            .drop_nulls()
            .sort(SortOptions::default())]);
    // a left join keeps every scanned row in order, only adding the labels column to it
    Ok(lf.join(
        lookup,
        [col(id.as_str())],
        [col(id.as_str())],
        JoinArgs::new(JoinType::Left),
    ))
}

fn apply_optional_filter(
    lf: LazyFrame,
    filter: &Option<Expr>,
    ctx: &LowerCtx,
) -> Result<LazyFrame, Error> {
    match filter {
        Some(expr) => Ok(lf.filter(lower_expr(expr, ctx)?)),
        None => Ok(lf),
    }
}

fn lower_expand(expand: &Expand, ctx: &LowerCtx) -> Result<LazyFrame, Error> {
    let input = lower_plan(&expand.input, ctx)?;
    // the relationships, filtered before joining, so rejected ones never multiply input rows.
    // Each has `_src` and `_dst` columns with the ids of its start and end nodes
    let rel_lf = scan_rel_types(ctx.graph, &expand.rel_var, &expand.rel_types)?;
    let rel_lf = apply_optional_filter(rel_lf, &expand.rel_filter, ctx)?;

    // step 1 joins each input row to every relationship leaving (or entering) its `from_var`
    // node. A node with 3 matching relationships turns into 3 rows, which is how a pattern
    // "fans out". The far end's id is kept as `TO_ID` for step 2. For `Right`, rows match on
    // `from._id = _src` and the far end is `_dst`. For `Left`, the roles swap

    // a single atomic `select` (rather than separate `rename`/`drop` calls) so projection
    // pushdown can't prune `from_col`/`to_col` out from under a later step that expects them
    let one_direction =
        |lf: LazyFrame, rel: LazyFrame, from_col: &'static str, to_col: &'static str| {
            lf.join(
                rel,
                [col(id_column(&expand.from_var))],
                [col(from_col)],
                keep_columns(JoinType::Inner),
            )
            .select([
                all().exclude_cols([from_col, to_col]).as_expr(),
                col(to_col).alias(TO_ID),
            ])
        };

    let joined = match expand.direction {
        Direction::Right => one_direction(input, rel_lf, SRC_COL, DST_COL),
        Direction::Left => one_direction(input, rel_lf, DST_COL, SRC_COL),
        // an undirected relationship can be traversed either way, so it's the union of both
        // directed joins. Cloning a LazyFrame only copies the plan, not any data
        Direction::Undirected => {
            let forward = one_direction(input.clone(), rel_lf.clone(), SRC_COL, DST_COL);
            // as in Neo4j, an undirected pattern matches a self-loop once, not in both directions
            let rel_lf = rel_lf.filter(col(SRC_COL).neq(col(DST_COL)));
            let reverse = one_direction(input, rel_lf, DST_COL, SRC_COL);
            concat([forward, reverse], UnionArgs::default())
                .map_err(|e| Error::wrap("failed to union undirected expand", e))?
        }
    };

    // step 2 resolves `TO_ID` to the node at the far end, then drops it, since the node's own
    // `to._id` column holds the same value
    let resolved = match &expand.to {
        // join the target's (filtered) scan. The inner join also enforces the target's labels,
        // dropping rows whose relationship leads to a node of some other label
        ExpandTarget::New(scan) => joined.join(
            lower_node_scan(scan, ctx)?,
            [col(TO_ID)],
            [col(id_column(&scan.var))],
            keep_columns(JoinType::Inner),
        ),
        // the target's columns are already in the row, so the relationship only has to lead
        // back to that same node
        ExpandTarget::Existing { var } => joined.filter(col(TO_ID).eq(col(id_column(var)))),
    };
    Ok(resolved.select([all().exclude_cols([TO_ID]).as_expr()]))
}

/// Scan the relationship `types` (all types if empty) for `var`, tagging each row with its source
/// type in a `var._type` column, ready to be joined on the [`SRC_COL`] and [`DST_COL`] columns.
fn scan_rel_types(graph: &Graph, var: &str, types: &[String]) -> Result<LazyFrame, Error> {
    let selected: Vec<String> = if types.is_empty() {
        graph.manifest().rel_types().map(str::to_string).collect()
    } else {
        types.to_vec()
    };
    if selected.is_empty() {
        return Err(Error::new("graph has no relationship tables"));
    }
    let frames = selected
        .iter()
        .map(|ty| {
            // `_src` and `_dst` aren't prefixed, since they're only needed by the expand that
            // consumes them, and the type, implied by which table a row came from, is made
            // into a column so `type(r)` works after tables are concatenated
            let lf = graph.scan_rel_table(ty)?.select([
                col(SRC_COL),
                col(DST_COL),
                lit(ty.clone()).alias(column(var, TYPE_COL)),
                col(ID_COL).alias(id_column(var)),
                all()
                    .exclude_cols([ID_COL, SRC_COL, DST_COL])
                    .as_expr()
                    .name()
                    .prefix(&format!("{var}.")),
            ]);
            Ok(lf)
        })
        .collect::<Result<Vec<_>, Error>>()?;
    if frames.len() == 1 {
        return Ok(frames.into_iter().next().unwrap());
    }
    concat(
        frames,
        UnionArgs {
            diagonal: true,
            ..Default::default()
        },
    )
    .map_err(|e| Error::wrap("failed to concat relationship tables", e))
}

/// `JoinArgs` for a join whose left/right key columns have different names. Inner joins coalesce
/// (silently drop the right-side key, renaming nothing) by default when the names differ, which
/// would break every later reference to that column. `one_direction` and the
/// `ExpandTarget::New` join both join on differently named keys, and rely on *both* surviving
/// under their own names.
fn keep_columns(how: JoinType) -> JoinArgs {
    JoinArgs {
        coalesce: JoinCoalesce::KeepColumns,
        ..JoinArgs::new(how)
    }
}

type PolarsExpr = polars::prelude::Expr;

// Translates a Cypher expression into a Polars expression, a description of a per-row
// computation over columns. Recursion follows the AST, lowering children before their parent,
// e.g. `p.born + 1` becomes `col("p.born") + lit(1)`
fn lower_expr(expr: &Expr, ctx: &LowerCtx) -> Result<PolarsExpr, Error> {
    Ok(match expr {
        Expr::Literal(lit_val, _) => lower_literal(lit_val),
        // parameters become literals, so Polars sees `$year` exactly as if `1965` were written
        Expr::Parameter(name, span) => lower_param(name, *span, ctx)?,
        // an entity is many columns, not one, so it has no single-column value to compute with
        Expr::Variable(name, span) => {
            return Err(ctx.unsupported(*span, format!("bare variable `{name}` in an expression")));
        }
        // `p.born` is just the `p.born` column, thanks to the `var.prop` naming of the scans
        Expr::Property { base, name, span } => match base.as_ref() {
            Expr::Variable(var, _) if name == ID_COL || ctx.property(var, name).is_some() => {
                col(column(var, name))
            }
            // as in Cypher, a property that none of the variable's tables have is null
            Expr::Variable(..) => lit(NULL),
            _ => {
                return Err(ctx.unsupported(*span, "property access on a non-variable expression"));
            }
        },
        Expr::Not(inner, _) => lower_expr(inner, ctx)?.not(),
        Expr::Neg(inner, _) => -lower_expr(inner, ctx)?,
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = lower_expr(lhs, ctx)?;
            let r = lower_expr(rhs, ctx)?;
            match op {
                // Cypher's integer division truncates, where Polars' floors, but subtracting
                // the remainder first makes the division exact, so both agree. E.g. -7 / 2 is
                // -3 in Cypher but -4 in Polars, while (-7 - -1) / 2 is -3 in both
                BinaryOp::Div if is_integer(lhs, ctx) && is_integer(rhs, ctx) => {
                    (l.clone() - remainder(l, r.clone())) / r
                }
                _ => lower_binary(*op, l, r),
            }
        }
        // Polars follows SQL's three-valued logic like Cypher, where `null = null` is null rather
        // than true, so `IS NULL` is the only way to test for null
        Expr::IsNull { expr, negated, .. } => {
            let e = lower_expr(expr, ctx)?;
            if *negated {
                e.is_not_null()
            } else {
                e.is_null()
            }
        }
        Expr::InList { expr, list, span } => {
            let needle = lower_expr(expr, ctx)?;
            match list.as_ref() {
                // chained equality ORs, since list literals are small
                Expr::List(items, _) => items
                    .iter()
                    .map(|item| Ok(needle.clone().eq(lower_expr(item, ctx)?)))
                    .collect::<Result<Vec<_>, Error>>()?
                    .into_iter()
                    .reduce(|a, b| a.or(b))
                    .unwrap_or_else(|| lit(false)),
                _ => {
                    return Err(
                        ctx.unsupported(*span, "IN with a non-literal-list right-hand side")
                    );
                }
            }
        }
        Expr::StringMatch {
            op, expr, pattern, ..
        } => {
            let e = lower_expr(expr, ctx)?;
            let p = lower_expr(pattern, ctx)?;
            match op {
                StringMatchOp::StartsWith => e.str().starts_with(p),
                StringMatchOp::EndsWith => e.str().ends_with(p),
                StringMatchOp::Contains => e.str().contains_literal(p),
            }
        }
        // builds a list per row from the item expressions. An empty list is rejected, since
        // `concat_list` needs at least one item to build from (and to take its type from)
        Expr::List(items, span) => {
            if items.is_empty() {
                return Err(ctx.unsupported(*span, "empty list literal"));
            }
            let values = items
                .iter()
                .map(|i| lower_expr(i, ctx))
                .collect::<Result<Vec<_>, _>>()?;
            concat_list(values).map_err(|e| Error::wrap("failed to build list literal", e))?
        }
        Expr::FunctionCall {
            name, args, span, ..
        } => lower_function(name, args, *span, ctx)?,
        // aggregates are lowered by `lower_aggregate`, so one reaching here is nested somewhere
        // that has no rows to aggregate, like `WHERE count(*) > 1`
        Expr::CountStar(span) => {
            return Err(ctx.unsupported(*span, "count(*) outside an aggregation"));
        }
    })
}

fn lower_literal(lit_val: &Literal) -> PolarsExpr {
    match lit_val {
        Literal::Int(n) => lit(*n),
        Literal::Float(n) => lit(*n),
        Literal::Str(s) => lit(s.clone()),
        Literal::Bool(b) => lit(*b),
        Literal::Null => lit(NULL),
    }
}

fn lower_param(name: &str, span: Span, ctx: &LowerCtx) -> Result<PolarsExpr, Error> {
    let value = ctx
        .params
        .get(name)
        .ok_or_else(|| ctx.unsupported(span, format!("missing parameter `${name}`")))?;
    Ok(match value {
        BoundParameter::Int(n) => lit(*n),
        BoundParameter::Float(n) => lit(*n),
        BoundParameter::Str(s) => lit(s.clone()),
        BoundParameter::Bool(b) => lit(*b),
        BoundParameter::Null => lit(NULL),
    })
}

fn lower_binary(op: BinaryOp, l: PolarsExpr, r: PolarsExpr) -> PolarsExpr {
    match op {
        BinaryOp::Add => l + r,
        BinaryOp::Sub => l - r,
        BinaryOp::Mul => l * r,
        BinaryOp::Div => l / r,
        BinaryOp::Mod => remainder(l, r),
        BinaryOp::Eq => l.eq(r),
        BinaryOp::Ne => l.neq(r),
        BinaryOp::Lt => l.lt(r),
        BinaryOp::Le => l.lt_eq(r),
        BinaryOp::Gt => l.gt(r),
        BinaryOp::Ge => l.gt_eq(r),
        BinaryOp::And => l.and(r),
        BinaryOp::Or => l.or(r),
        BinaryOp::Xor => l.xor(r),
    }
}

/// Cypher's remainder, which has the dividend's sign, where Polars' has the divisor's.
fn remainder(l: PolarsExpr, r: PolarsExpr) -> PolarsExpr {
    // e.g. -7 % 3 is 2 in Polars but -1 in Cypher. The two differ by exactly the divisor
    // whenever the remainder is non-zero and the operands' signs differ, so subtract it then
    let rem = l.clone() % r.clone();
    let signs_differ = l.lt(lit(0)).xor(r.clone().lt(lit(0)));
    when(rem.clone().neq(lit(0)).and(signs_differ))
        .then(rem.clone() - r)
        .otherwise(rem)
}

/// Whether `expr` is statically known to evaluate to an integer.
// a tiny static type inference. Lowering builds the Polars expression before any data exists, so
// the choice between integer and float division has to be made from the query and the schema
fn is_integer(expr: &Expr, ctx: &LowerCtx) -> bool {
    match expr {
        Expr::Literal(Literal::Int(_), _) => true,
        Expr::Parameter(name, _) => matches!(ctx.params.get(name), Some(BoundParameter::Int(_))),
        Expr::Property { .. } => property_dtype(expr, ctx) == Some(PropertyType::Int64),
        Expr::Neg(inner, _) => is_integer(inner, ctx),
        Expr::Binary {
            op: BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod,
            lhs,
            rhs,
            ..
        } => is_integer(lhs, ctx) && is_integer(rhs, ctx),
        Expr::FunctionCall { name, args, .. } => match name.to_ascii_lowercase().as_str() {
            "id" | "size" => true,
            "abs" => args.first().is_some_and(|arg| is_integer(arg, ctx)),
            _ => false,
        },
        _ => false,
    }
}

fn property_dtype(expr: &Expr, ctx: &LowerCtx) -> Option<PropertyType> {
    let Expr::Property { base, name, .. } = expr else {
        return None;
    };
    let Expr::Variable(var, _) = base.as_ref() else {
        return None;
    };
    ctx.property(var, name).map(|p| p.dtype)
}

fn lower_function(
    name: &str,
    args: &[Expr],
    span: Span,
    ctx: &LowerCtx,
) -> Result<PolarsExpr, Error> {
    match name.to_ascii_lowercase().as_str() {
        "id" => {
            let [Expr::Variable(var, _)] = args else {
                return Err(ctx.unsupported(span, "id() requires a single variable argument"));
            };
            Ok(col(id_column(var)))
        }
        // the first non-null argument, built as a chain, `a.fill_null(b).fill_null(c)`
        "coalesce" => {
            if args.is_empty() {
                return Err(ctx.unsupported(span, "coalesce() requires at least one argument"));
            }
            let mut it = args.iter();
            let first = lower_expr(it.next().unwrap(), ctx)?;
            it.try_fold(first, |acc, a| Ok(acc.fill_null(lower_expr(a, ctx)?)))
        }
        "toupper" => Ok(lower_expr(&args_one(args, span, ctx)?, ctx)?
            .str()
            .to_uppercase()),
        "tolower" => Ok(lower_expr(&args_one(args, span, ctx)?, ctx)?
            .str()
            .to_lowercase()),
        "abs" => Ok(lower_expr(&args_one(args, span, ctx)?, ctx)?.abs()),
        "labels" => match args {
            [Expr::Variable(var, _)] if ctx.entity_kind(var) == Some(EntityKind::Node) => {
                Ok(col(column(var, LABELS_COL)))
            }
            _ => Err(ctx.unsupported(span, "labels() requires a node variable")),
        },
        "type" => match args {
            [Expr::Variable(var, _)] if ctx.entity_kind(var) == Some(EntityKind::Relationship) => {
                Ok(col(column(var, TYPE_COL)))
            }
            _ => Err(ctx.unsupported(span, "type() requires a relationship variable")),
        },
        "size" => lower_size(args, span, ctx),
        other => Err(ctx.unsupported(span, format!("function `{other}`"))),
    }
}

fn args_one(args: &[Expr], span: Span, ctx: &LowerCtx) -> Result<Expr, Error> {
    match args {
        [only] => Ok(only.clone()),
        _ => Err(ctx.unsupported(span, "expected exactly one argument")),
    }
}

fn lower_size(args: &[Expr], span: Span, ctx: &LowerCtx) -> Result<PolarsExpr, Error> {
    let arg = args_one(args, span, ctx)?;
    let dtype = property_dtype(&arg, ctx);
    let e = lower_expr(&arg, ctx)?;
    // `size` works on both lists and strings, and which one is decided from the schema. Anything
    // not known to be a list is assumed to be a string
    let len = match dtype {
        Some(ty) if ty.inner().is_some() => e.list().len(),
        _ => e.str().len_chars(),
    };
    // Cypher's `size` returns an INTEGER
    Ok(len.cast(DataType::Int64))
}

// gathers an entity's flat `var.*` columns back into a single struct column whose fields drop the
// `var.` prefix, so `RETURN n` yields one `n` column like `{_id, _labels, name, born}`
fn lower_entity(var: &str, kind: EntityKind, ctx: &LowerCtx) -> Result<PolarsExpr, Error> {
    let mut fields = vec![col(id_column(var)).alias(ID_COL)];
    fields.push(match kind {
        EntityKind::Node => col(column(var, LABELS_COL)).alias(LABELS_COL),
        EntityKind::Relationship => col(column(var, TYPE_COL)).alias(TYPE_COL),
    });
    fields.extend(
        ctx.properties(var)
            .into_iter()
            .map(|p| col(column(var, &p.name)).alias(p.name.clone())),
    );
    Ok(as_struct(fields))
}

fn lower_project_item(item: &ProjectItem, ctx: &LowerCtx) -> Result<PolarsExpr, Error> {
    let expr = match &item.expr {
        ProjectExpr::Scalar(e) => lower_expr(e, ctx)?,
        ProjectExpr::Entity { var, kind } => lower_entity(var, *kind, ctx)?,
        ProjectExpr::Aggregate {
            func,
            arg,
            distinct,
        } => {
            return lower_aggregate(*func, arg.as_ref(), *distinct, &item.name, ctx);
        }
    };
    Ok(expr.alias(item.name.clone()))
}

fn lower_aggregate(
    func: AggFunc,
    arg: Option<&Expr>,
    distinct: bool,
    alias: &str,
    ctx: &LowerCtx,
) -> Result<PolarsExpr, Error> {
    // these are written as ordinary column expressions, but inside `group_by().agg()` Polars
    // evaluates each one once per group, over just that group's rows
    let e = match (func, arg) {
        // `count(*)` counts rows, including those with nulls, which is just the group's length.
        // Cast because Polars' lengths are unsigned, while Cypher's integers are signed 64-bit
        (AggFunc::CountStar, _) => return Ok(len().cast(DataType::Int64).alias(alias)),
        // a node or relationship is counted by its id, and collected as its entity struct
        (AggFunc::Count, Some(Expr::Variable(var, _))) => col(id_column(var)),
        (AggFunc::Collect, Some(Expr::Variable(var, span))) => {
            let kind = ctx
                .entity_kind(var)
                .ok_or_else(|| ctx.error(*span, format!("unknown variable `{var}`")))?;
            lower_entity(var, kind, ctx)?
        }
        (_, Some(arg)) => lower_expr(arg, ctx)?,
        (_, None) => return Err(Error::new(format!("`{alias}` requires an argument"))),
    };
    // `count(DISTINCT x)` dedupes the values within each group before reducing them
    let e = if distinct { e.unique_stable() } else { e };
    let out = match func {
        // unlike `count(*)`, Polars' `count` skips nulls, which is also what Cypher's `count(x)`
        // does
        AggFunc::Count => e.count().cast(DataType::Int64),
        AggFunc::Sum => e.sum(),
        AggFunc::Avg => e.mean(),
        AggFunc::Min => e.min(),
        AggFunc::Max => e.max(),
        // as in Cypher, `collect` skips nulls
        // `implode` turns the group's values into a single list value
        AggFunc::Collect => e.drop_nulls().implode(true),
        AggFunc::CountStar => unreachable!(),
    };
    Ok(out.alias(alias))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::OnceLock;

    use chrono::NaiveDate;
    use polars::prelude::*;

    use crate::layout::Graph;
    use crate::{BoundParameter, GraphWriter, Properties, Value};

    #[test]
    fn return_entity() {
        let graph = movies();
        let df = run(graph, "MATCH (m:Movie {title: 'The Matrix'}) RETURN m");
        assert_eq!(df.height(), 1);
        let s = df.column("m").unwrap().struct_().unwrap();
        let title = s.field_by_name("title").unwrap();
        let title: &str = title.str().unwrap().get(0).unwrap();
        assert_eq!(title, "The Matrix");
        let labels = s.field_by_name("_labels").unwrap();
        assert_eq!(first_list(&labels.into_column()), vec!["Movie"]);
    }

    #[test]
    fn return_properties() {
        let graph = movies();
        let df = run(
            graph,
            "MATCH (p:Person) WHERE p.name = 'Keanu Reeves' RETURN p.name, p.born",
        );
        assert_eq!(df.height(), 1);
        let born: i64 = df.column("p.born").unwrap().i64().unwrap().get(0).unwrap();
        assert_eq!(born, 1964);
    }

    #[test]
    fn relationship_pattern_and_count() {
        let graph = movies();
        let df = run(
            graph,
            "MATCH (p:Person)-[:ACTED_IN]->(m:Movie {title: 'The Matrix'}) \
             RETURN p.name ORDER BY p.name",
        );
        let names: Vec<&str> = df
            .column("p.name")
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(
            names,
            vec![
                "Carrie-Anne Moss",
                "Emil Eifrem",
                "Hugo Weaving",
                "Keanu Reeves",
                "Laurence Fishburne"
            ]
        );
    }

    #[test]
    fn count_aggregation_with_implicit_grouping() {
        let graph = movies();
        let df = run(
            graph,
            "MATCH (p:Person)-[:DIRECTED]->(m:Movie) \
             RETURN p.name, count(*) AS c ORDER BY c DESC, p.name",
        );
        let names: Vec<&str> = df
            .column("p.name")
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let counts: Vec<i64> = df
            .column("c")
            .unwrap()
            .i64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(
            names,
            vec!["Lana Wachowski", "Lilly Wachowski", "Taylor Hackford"]
        );
        assert_eq!(counts, vec![2, 2, 1]);
    }

    #[test]
    fn parameterized_where() {
        let graph = movies();
        let mut params = HashMap::new();
        params.insert("year".to_string(), BoundParameter::Int(1965));
        let df = run_with_params(
            graph,
            "MATCH (p:Person) WHERE p.born < $year RETURN count(*) AS c",
            params,
        );
        let c: i64 = df.column("c").unwrap().i64().unwrap().get(0).unwrap();
        assert!(c > 0, "expected at least one person born before 1965");
    }

    #[test]
    fn undirected_pattern() {
        let graph = movies();
        // DIRECTED only goes Person -> Movie; an undirected match from the Movie side should
        // still find directors
        let df = run(
            graph,
            "MATCH (m:Movie {title: 'The Matrix'})-[:DIRECTED]-(p:Person) \
             RETURN p.name ORDER BY p.name",
        );
        let names: Vec<&str> = df
            .column("p.name")
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(names, vec!["Lana Wachowski", "Lilly Wachowski"]);
    }

    #[test]
    fn distinct_order_skip_limit() {
        let graph = movies();
        let df = run(
            graph,
            "MATCH (p:Person)-[:ACTED_IN]->(m:Movie) \
             RETURN DISTINCT p.name AS name ORDER BY name SKIP 1 LIMIT 2",
        );
        assert_eq!(df.height(), 2);
    }

    #[test]
    fn multi_label_pattern() {
        let graph = movies();
        let df = run(
            graph,
            "MATCH (a:Actor:Artist) RETURN a.name ORDER BY a.name",
        );
        let names: Vec<&str> = df
            .column("a.name")
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(names, vec!["Ada", "Bo"]);
    }

    #[test]
    fn self_loop_pattern() {
        let graph = movies();
        let df = run(graph, "MATCH (a:Actor)-[:KNOWS]->(a) RETURN a.name");
        assert_eq!(df.height(), 1);
        let name: &str = df.column("a.name").unwrap().str().unwrap().get(0).unwrap();
        assert_eq!(name, "Ada");
    }

    #[test]
    fn functions_id_toupper_size_abs_coalesce() {
        let graph = movies();
        let df = run(
            graph,
            "MATCH (p:Artist) WHERE p.name = 'Ada' \
             RETURN id(p), toUpper(p.name), size(p.name), abs(-3), coalesce(p.score, 0.0)",
        );
        assert_eq!(df.height(), 1);
        let upper: &str = df
            .column("toUpper(p.name)")
            .unwrap()
            .str()
            .unwrap()
            .get(0)
            .unwrap();
        assert_eq!(upper, "ADA");
    }

    #[test]
    fn unknown_label_is_an_error() {
        let err = plan_error("MATCH (x:NoSuchLabel) RETURN x");
        assert!(err.contains("NoSuchLabel"), "message was: {err}");
    }

    #[test]
    fn unknown_variable_is_an_error() {
        let err = plan_error("MATCH (p:Person) WHERE x.name = 'Ada' RETURN p.name");
        assert!(err.contains("unknown variable `x`"), "message was: {err}");
    }

    #[test]
    fn default_column_names_are_the_item_text() {
        let df = run(
            movies(),
            "MATCH (a:Artist {name: 'Ada'}) RETURN a.name + 'x', coalesce(a.score, 1.0), (1+2)",
        );
        let names: Vec<&str> = df
            .get_column_names()
            .into_iter()
            .map(|n| n.as_str())
            .collect();
        assert_eq!(
            names,
            vec!["a.name + 'x'", "coalesce(a.score, 1.0)", "(1+2)"]
        );
    }

    #[test]
    fn count_and_collect_entities() {
        let df = run(
            movies(),
            "MATCH (p:Person)-[:DIRECTED]->(m:Movie) \
             RETURN m.title, count(p) AS c, collect(p) AS directors ORDER BY c DESC, m.title",
        );
        assert_eq!(ints(&df, "c"), vec![2, 2, 1]);
        let directors = df.column("directors").unwrap().list().unwrap();
        let first = directors.get_as_series(0).unwrap();
        let names = first.struct_().unwrap().field_by_name("name").unwrap();
        let mut names: Vec<&str> = names.str().unwrap().iter().flatten().collect();
        names.sort();
        assert_eq!(names, vec!["Lana Wachowski", "Lilly Wachowski"]);
    }

    #[test]
    fn order_by_aggregate() {
        let df = run(
            movies(),
            "MATCH (p:Person)-[:DIRECTED]->(:Movie) \
             RETURN p.name, count(*) ORDER BY count(*), p.name LIMIT 1",
        );
        assert_eq!(strings(&df, "p.name"), vec!["Taylor Hackford"]);
    }

    #[test]
    fn order_by_expression_that_is_not_returned() {
        let df = run(
            movies(),
            "MATCH (p:Person) RETURN p.name ORDER BY p.born LIMIT 2",
        );
        assert_eq!(df.get_column_names(), vec!["p.name"]);
        assert_eq!(strings(&df, "p.name"), vec!["Al Pacino", "Taylor Hackford"]);
        let err = plan_error("MATCH (p:Person) RETURN DISTINCT p.name ORDER BY p.born");
        assert!(err.contains("DISTINCT"), "message was: {err}");
    }

    #[test]
    fn skip_and_limit_parameters() {
        let params = HashMap::from([
            ("skip".to_string(), BoundParameter::Int(1)),
            ("limit".to_string(), BoundParameter::Int(2)),
        ]);
        let df = run_with_params(
            movies(),
            "MATCH (m:Movie) RETURN m.title ORDER BY m.title SKIP $skip LIMIT $limit",
            params,
        );
        assert_eq!(
            strings(&df, "m.title"),
            vec!["The Matrix", "The Matrix Reloaded"]
        );
        let err = plan_error("MATCH (m:Movie) RETURN m.title SKIP -1");
        assert!(err.contains("non-negative"), "message was: {err}");
    }

    #[test]
    fn string_match_parameter() {
        let params = HashMap::from([("prefix".to_string(), BoundParameter::from("Lan"))]);
        let df = run_with_params(
            movies(),
            "MATCH (p:Person) WHERE p.name STARTS WITH $prefix RETURN p.name",
            params,
        );
        assert_eq!(strings(&df, "p.name"), vec!["Lana Wachowski"]);
    }

    #[test]
    fn lowering_errors_point_at_the_query_text() {
        let err = plan_error("MATCH (p:Person) RETURN nope(p.name)");
        assert!(
            err.contains("unsupported: function `nope`"),
            "message was: {err}"
        );
        assert!(err.contains("--> line 1:25"), "message was: {err}");
    }

    #[test]
    fn unlabeled_nodes() {
        let df = run(
            movies(),
            "MATCH (:Actor {name: 'Bo'})-[:KNOWS]->(n) RETURN n.name, labels(n) AS labels",
        );
        assert_eq!(strings(&df, "n.name"), vec!["Stranger"]);
        assert!(first_list(df.column("labels").unwrap()).is_empty());
    }

    #[test]
    fn undirected_self_loop_matches_once() {
        let df = run(
            movies(),
            "MATCH (a:Actor)-[:KNOWS]-(a) RETURN count(*) AS c",
        );
        assert_eq!(ints(&df, "c"), vec![1]);
    }

    #[test]
    fn collect_skips_nulls() {
        let df = run(movies(), "MATCH (a:Artist) RETURN collect(a.tags) AS tags");
        let tags = df.column("tags").unwrap().list().unwrap();
        assert_eq!(tags.get_as_series(0).unwrap().len(), 1);
    }

    #[test]
    fn disconnected_patterns() {
        let df = run(
            movies(),
            "MATCH (s:Studio), (r:Release) RETURN s.name, r.title",
        );
        assert_eq!(strings(&df, "r.title"), vec!["Film A"]);
        let df = run(movies(), "MATCH (m:Movie), (s:Studio) RETURN count(*) AS c");
        assert_eq!(ints(&df, "c"), vec![3]);
    }

    #[test]
    fn anonymous_relationship_uniqueness() {
        // each of the five actors pairs with the four others, but never with themselves
        let df = run(
            movies(),
            "MATCH (:Person)-[:ACTED_IN]->(:Movie {title: 'The Matrix'})<-[:ACTED_IN]-(:Person) \
             RETURN count(*) AS c",
        );
        assert_eq!(ints(&df, "c"), vec![20]);
        let df = run(
            movies(),
            "MATCH (:Actor)-[:WORKED_WITH {project: 'Film A'}]->(:Actor) RETURN count(*) AS c",
        );
        assert_eq!(ints(&df, "c"), vec![1]);
    }

    #[test]
    fn missing_property_is_null() {
        let df = run(
            movies(),
            "MATCH (m:Movie) WHERE m.born IS NULL RETURN count(*) AS c",
        );
        assert_eq!(ints(&df, "c"), vec![3]);
    }

    #[test]
    fn labels_are_the_full_label_set() {
        let df = run(
            movies(),
            "MATCH (a:Actor {name: 'Ada'}) RETURN labels(a) AS labels, a",
        );
        assert_eq!(
            first_list(df.column("labels").unwrap()),
            vec!["Actor", "Artist"]
        );
        let a = df.column("a").unwrap().struct_().unwrap();
        let entity_labels = a.field_by_name("_labels").unwrap().into_column();
        assert_eq!(first_list(&entity_labels), vec!["Actor", "Artist"]);
        let df = run(
            movies(),
            "MATCH (n {name: 'Cy'}) RETURN labels(n) AS labels",
        );
        assert_eq!(
            first_list(df.column("labels").unwrap()),
            vec!["Artist", "Director"]
        );
    }

    #[test]
    fn size_of_relationship_list_property() {
        let df = run(
            movies(),
            "MATCH (:Person {name: 'Keanu Reeves'})-[r:ACTED_IN]->(:Movie {title: 'The Matrix'}) \
             RETURN size(r.roles) AS c",
        );
        assert_eq!(ints(&df, "c"), vec![1]);
    }

    #[test]
    fn integer_division_and_remainder_truncate() {
        let df = run(
            movies(),
            "MATCH (s:Studio) RETURN -7 / 2 AS q, -7 % 3 AS a, 7 % -3 AS b, 7 % 3 AS c, \
             -7.5 % 2 AS d, -7.0 / 2 AS f",
        );
        for (name, expected) in [("q", -3), ("a", -1), ("b", 1), ("c", 1)] {
            assert_eq!(ints(&df, name), vec![expected], "column {name}");
        }
        assert_eq!(df.column("d").unwrap().f64().unwrap().get(0), Some(-1.5));
        assert_eq!(df.column("f").unwrap().f64().unwrap().get(0), Some(-3.5));
    }

    #[test]
    fn order_by_sorts_nulls() {
        let cypher = "MATCH (n) WHERE n.name IN ['Bo', 'Cy', 'Stranger'] RETURN n.name \
                      ORDER BY n.score";
        let df = run(movies(), cypher);
        assert_eq!(strings(&df, "n.name"), vec!["Cy", "Bo", "Stranger"]);
        let df = run(movies(), &format!("{cypher} DESC"));
        assert_eq!(strings(&df, "n.name"), vec!["Stranger", "Bo", "Cy"]);
    }

    #[test]
    fn inline_property_map_referencing_variable() {
        // only Ada's self-loop joins two nodes with the same name
        let df = run(
            movies(),
            "MATCH (a:Actor)-[:KNOWS]->(b {name: a.name}) RETURN b.name",
        );
        assert_eq!(strings(&df, "b.name"), vec!["Ada"]);
        let err = plan_error("MATCH (a:Actor {name: zz.name}) RETURN a");
        assert!(err.contains("unknown variable `zz`"), "{err}");
    }

    #[test]
    fn rebinding_variable() {
        for (cypher, expected) in [
            ("MATCH (a)-[a]->(b) RETURN b", "`a` is already bound"),
            (
                "MATCH (a)-[r]->(r) RETURN a",
                "`r` is already bound to a relationship",
            ),
            (
                "MATCH (a)-[r]->(b), (b)-[r]->(c) RETURN a",
                "`r` is already bound",
            ),
        ] {
            let err = plan_error(cypher);
            assert!(err.contains(expected), "{cypher}: {err}");
        }
    }

    #[test]
    fn anonymous_names_never_clash_with_variables() {
        let graph = movies();
        let expected = run(
            graph,
            "MATCH (:Person)-[:ACTED_IN]->(m:Movie) RETURN count(*) AS n",
        );
        // the anonymous relationship would otherwise be named `_anon2`
        let df = run(
            graph,
            "MATCH (:Person)-[:ACTED_IN]->(_anon2:Movie) RETURN count(*) AS n",
        );
        assert_eq!(ints(&df, "n"), ints(&expected, "n"));
        // the anonymous node can't be referred to by its generated name
        let err = plan_error("MATCH (:Person) RETURN _anon1");
        assert!(err.contains("unknown variable `_anon1`"), "{err}");
    }

    #[test]
    fn keywords_as_labels() {
        let err = plan_error("MATCH (o:Order) RETURN o");
        assert!(err.contains("unknown label `Order`"), "{err}");
    }

    /// A subset of `tests/fixtures/movies.cypher`, written with a [`GraphWriter`] then read back.
    fn movies() -> &'static Graph {
        static GRAPH: OnceLock<Graph> = OnceLock::new();
        GRAPH.get_or_init(|| {
            let out_dir = std::env::temp_dir()
                .join(format!("polars-cypher-plan-test-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&out_dir);
            let mut writer = GraphWriter::create(&out_dir).unwrap();
            add_movies(&mut writer);
            writer.write().unwrap();
            Graph::open(&out_dir).unwrap_or_else(|e| panic!("open failed: {e}"))
        })
    }

    fn add_movies(w: &mut GraphWriter) {
        let mut person = |name: &str, born: i64| {
            let properties = props([("name", string(name)), ("born", Value::Int(born))]);
            w.add_node(["Person"], properties).unwrap()
        };
        let keanu = person("Keanu Reeves", 1964);
        let carrie = person("Carrie-Anne Moss", 1967);
        let laurence = person("Laurence Fishburne", 1961);
        let hugo = person("Hugo Weaving", 1960);
        let lilly = person("Lilly Wachowski", 1967);
        let lana = person("Lana Wachowski", 1965);
        let joel = person("Joel Silver", 1952);
        let emil = person("Emil Eifrem", 1978);
        let taylor = person("Taylor Hackford", 1944);
        let charlize = person("Charlize Theron", 1975);
        let al = person("Al Pacino", 1940);

        let mut movie = |title: &str, released: i64, tagline: &str| {
            let properties = props([
                ("title", string(title)),
                ("released", Value::Int(released)),
                ("tagline", string(tagline)),
            ]);
            w.add_node(["Movie"], properties).unwrap()
        };
        let matrix = movie("The Matrix", 1999, "Welcome to the Real World");
        let reloaded = movie("The Matrix Reloaded", 2003, "Free your mind");
        let devils = movie("The Devil's Advocate", 1997, "Evil has its winning ways");

        let mut acted_in = |actor, movie, role: &str| {
            let roles = Value::List(vec![string(role)]);
            w.add_relationship(actor, movie, "ACTED_IN", props([("roles", roles)]))
                .unwrap()
        };
        acted_in(keanu, matrix, "Neo");
        acted_in(carrie, matrix, "Trinity");
        acted_in(laurence, matrix, "Morpheus");
        acted_in(hugo, matrix, "Agent Smith");
        acted_in(emil, matrix, "Emil");
        acted_in(keanu, reloaded, "Neo");
        acted_in(carrie, reloaded, "Trinity");
        acted_in(laurence, reloaded, "Morpheus");
        acted_in(hugo, reloaded, "Agent Smith");
        acted_in(keanu, devils, "Kevin Lomax");
        acted_in(charlize, devils, "Mary Ann Lomax");
        acted_in(al, devils, "John Milton");

        for (src, dst, rel_type) in [
            (lilly, matrix, "DIRECTED"),
            (lana, matrix, "DIRECTED"),
            (lilly, reloaded, "DIRECTED"),
            (lana, reloaded, "DIRECTED"),
            (taylor, devils, "DIRECTED"),
            (joel, matrix, "PRODUCED"),
            (joel, reloaded, "PRODUCED"),
        ] {
            w.add_relationship(src, dst, rel_type, Properties::new())
                .unwrap();
        }

        // edge cases, labeled `Artist` rather than `Person` and given properties the movies don't
        // have, since property types are unified by name across the whole graph
        let artist = |w: &mut GraphWriter, labels: [&str; 2], properties| {
            w.add_node(labels, properties).unwrap()
        };
        // `score` mixes floats with an integer, so it's widened to float
        let tags = Value::List(vec![string("lead"), string("stunt")]);
        let ada = artist(
            w,
            ["Actor", "Artist"],
            props([
                ("name", string("Ada")),
                ("score", Value::Float(4.5)),
                ("tags", tags),
            ]),
        );
        let bo = artist(
            w,
            ["Actor", "Artist"],
            props([("name", string("Bo")), ("score", Value::Int(3))]),
        );
        let cy = artist(
            w,
            ["Director", "Artist"],
            props([("name", string("Cy")), ("score", Value::Float(2.5))]),
        );
        let founded = NaiveDate::from_ymd_opt(1995, 6, 15)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap();
        let studio = w
            .add_node(
                ["Studio"],
                props([
                    ("name", string("Big Studio")),
                    (
                        "founded",
                        Value::Datetime {
                            micros: founded.and_utc().timestamp_micros(),
                            utc: true,
                        },
                    ),
                    (
                        "location",
                        string("point({x: -0.12, y: 51.5, crs: 'wgs-84'})"),
                    ),
                ]),
            )
            .unwrap();
        let opened = NaiveDate::from_ymd_opt(2001, 2, 3).unwrap();
        let premiere = opened.and_hms_opt(19, 30, 0).unwrap();
        let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
        let ratings = Value::List([4, 5, 3].map(Value::Int).to_vec());
        w.add_node(
            ["Release"],
            props([
                ("title", string("Film A")),
                ("opened", Value::Date((opened - epoch).num_days() as i32)),
                (
                    "premiere",
                    Value::Datetime {
                        micros: premiere.and_utc().timestamp_micros(),
                        utc: false,
                    },
                ),
                ("runtime", string("PT1H45M")),
                ("ratings", ratings),
            ]),
        )
        .unwrap();

        w.add_relationship(ada, ada, "KNOWS", props([("since", Value::Int(2010))]))
            .unwrap();
        for project in ["Film A", "Film B"] {
            let properties = props([("project", string(project))]);
            w.add_relationship(ada, bo, "WORKED_WITH", properties)
                .unwrap();
        }
        w.add_relationship(cy, studio, "WORKS_FOR", Properties::new())
            .unwrap();
        let stranger = w
            .add_node(Vec::<&str>::new(), props([("name", string("Stranger"))]))
            .unwrap();
        w.add_relationship(bo, stranger, "KNOWS", Properties::new())
            .unwrap();
    }

    fn run(graph: &Graph, cypher: &str) -> DataFrame {
        run_with_params(graph, cypher, HashMap::new())
    }

    fn run_with_params(
        graph: &Graph,
        cypher: &str,
        params: HashMap<String, BoundParameter>,
    ) -> DataFrame {
        let (_, lf) = super::plan_query(graph, cypher, &params)
            .unwrap_or_else(|e| panic!("plan failed for `{cypher}`: {e}"));
        lf.collect()
            .unwrap_or_else(|e| panic!("collect failed for `{cypher}`: {e}"))
    }

    fn plan_error(cypher: &str) -> String {
        match super::plan_query(movies(), cypher, &HashMap::new()) {
            Ok(_) => panic!("`{cypher}` should fail to plan"),
            Err(e) => e.to_string(),
        }
    }

    fn strings(df: &DataFrame, name: &str) -> Vec<String> {
        let column = df.column(name).unwrap().str().unwrap();
        column.iter().flatten().map(str::to_string).collect()
    }

    fn ints(df: &DataFrame, name: &str) -> Vec<i64> {
        let column = df.column(name).unwrap().cast(&DataType::Int64).unwrap();
        column.i64().unwrap().iter().flatten().collect()
    }

    /// The strings in the first row of a list column.
    fn first_list(column: &Column) -> Vec<String> {
        let first = column.list().unwrap().get_as_series(0).unwrap();
        first
            .str()
            .unwrap()
            .iter()
            .flatten()
            .map(str::to_string)
            .collect()
    }

    fn props<const N: usize>(props: [(&str, Value); N]) -> Properties {
        props.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
    }

    fn string(s: &str) -> Value {
        Value::String(s.to_string())
    }
}
