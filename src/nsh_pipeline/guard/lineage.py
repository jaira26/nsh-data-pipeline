"""Column lineage over a qualified query: what each output column carries (decisions 97, 98).

For every SELECT, walking CTEs, derived tables, predicate/scalar subqueries and set operations, each column gets a
ColInfo:
    phi      derived from a PHI column (semantic layer ``phi: true``) without being neutralised by COUNT
    person   a count of members/people (small-cell suppression applies to it)
    usd      derived from a money column (unit USD)
    tenant   a bare reference to a view's tenant column (client_id)

PHI propagates through every expression and function except COUNT / COUNT(DISTINCT): MAX(member_id) still returns a
member id, COUNT(DISTINCT member_id) does not. The walk also reports, per SELECT,
    - a PHI value compared to a literal anywhere (GUARD-PHI-002)
    - for broker/client users, a tenant column compared to a client outside the scope, or with any operator other
      than = / IN (GUARD-TENANT-003)
The caller checks the root's outputs and top-level ORDER BY (GUARD-PHI-001).

Input must be qualified (sqlglot.optimizer.qualify), so every column names the alias of its source.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from sqlglot import exp

COMPARISONS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.ILike, exp.In, exp.Between,
               exp.NullSafeEQ, exp.NullSafeNEQ, exp.SimilarTo, exp.RegexpLike, exp.Glob)
VALUE_AGGREGATES = (exp.Sum, exp.Max, exp.Min, exp.Avg, exp.AnyValue, exp.First, exp.Last, exp.Median)


@dataclass(frozen=True)
class ColInfo:
    phi: bool = False
    person: bool = False
    usd: bool = False
    tenant: bool = False

    def __or__(self, other: ColInfo) -> ColInfo:
        return ColInfo(self.phi or other.phi, self.person or other.person, self.usd or other.usd,
                       self.tenant or other.tenant)


NONE = ColInfo()


@dataclass
class Relation:
    """Columns of a source (governed view, CTE or derived table) and whether one row = one person."""
    columns: dict[str, ColInfo]
    person_grain: bool = False


@dataclass
class Finding:
    rule_id: str
    detail: str


@dataclass
class LineageResult:
    outputs: list[tuple[str, ColInfo]]
    order_phi: list[str] = field(default_factory=list)   # top-level ORDER BY expressions that carry PHI
    findings: list[Finding] = field(default_factory=list)


def arg(node: exp.Expression, *names: str):
    """node.args[name] for the first name present (sqlglot renamed e.g. with -> with_ between versions)."""
    for name in names:
        value = node.args.get(name)
        if value is not None:
            return value
    return None


def closest_select(node: exp.Expression) -> exp.Expression | None:
    parent = node.parent
    while parent is not None and not isinstance(parent, (exp.Select, exp.SetOperation)):
        parent = parent.parent
    return parent


class Lineage:
    """Walks one qualified query. ``views``: governed view -> Relation; ``scope``: client ids (None = internal)."""

    def __init__(self, views: dict[str, Relation], scope: tuple[str, ...] | None):
        self.views = views
        self.scope = None if scope is None else set(scope)
        self.findings: list[Finding] = []
        self._root: exp.Expression | None = None
        self._root_scope: tuple[dict, dict] = ({}, {})

    # ---- entry point -------------------------------------------------------------------------------------------
    def run(self, root: exp.Expression) -> LineageResult:
        self._root = root
        relation = self.query(root, {}, {})
        order_phi = []
        order = arg(root, "order")
        if order is not None:
            outputs = dict(relation.columns)
            sources, nested = self._root_scope
            for ordered in order.expressions:
                target = ordered.this
                if isinstance(target, exp.Column) and not target.table and target.name in outputs:
                    info = outputs[target.name]
                else:
                    info = self.expr_info(target, sources, nested)
                if info.phi:
                    order_phi.append(target.sql("duckdb"))
        unique = list({(f.rule_id, f.detail): f for f in self.findings}.values())
        return LineageResult(outputs=list(relation.columns.items()), order_phi=order_phi, findings=unique)

    # ---- queries -----------------------------------------------------------------------------------------------
    def query(self, node: exp.Expression, ctes: dict[str, Relation], outer: dict[str, Relation]) -> Relation:
        if isinstance(node, exp.Subquery):
            return self.query(node.this, ctes, outer)
        ctes = self._with(node, ctes, outer)
        if isinstance(node, exp.SetOperation):
            left = self.query(node.left, ctes, outer)
            right = self.query(node.right, ctes, outer)
            right_infos = list(right.columns.values())
            columns = {name: info | (right_infos[i] if i < len(right_infos) else NONE)
                       for i, (name, info) in enumerate(left.columns.items())}
            return Relation(columns, person_grain=left.person_grain and right.person_grain)
        if not isinstance(node, exp.Select):
            return Relation({})
        sources = {**outer, **self._sources_of(node, ctes)}
        nested = self._nested_selects(node, ctes, sources)
        if node is self._root:
            self._root_scope = (sources, nested)
        self._check_predicates(node, sources, nested)
        columns = {}
        for i, projection in enumerate(node.expressions):
            name = projection.alias_or_name or f"_col_{i}"
            columns[name] = self.expr_info(projection, sources, nested)
        return Relation(columns, person_grain=self._person_grain(node, sources, nested))

    def _with(self, node, ctes, outer) -> dict[str, Relation]:
        with_ = arg(node, "with_", "with")
        if with_ is None:
            return ctes
        ctes = dict(ctes)
        for cte in with_.expressions:
            ctes[cte.alias] = self.query(cte.this, ctes, outer)
        return ctes

    def _sources_of(self, select: exp.Select, ctes: dict[str, Relation]) -> dict[str, Relation]:
        sources = {}
        items = []
        from_ = arg(select, "from_", "from")
        if from_ is not None:
            items.append(from_.this)
        items += [join.this for join in select.args.get("joins") or []]
        for item in items:
            if isinstance(item, exp.Table):
                name = item.name
                if not item.db and name in ctes:
                    relation = ctes[name]
                else:
                    relation = self.views.get(name, Relation({}))
                sources[item.alias_or_name] = relation
            elif isinstance(item, exp.Subquery):
                sources[item.alias_or_name] = self.query(item.this, ctes, {})
        return sources

    def _nested_selects(self, select, ctes, sources) -> dict[int, Relation]:
        """Predicate / scalar subqueries directly inside ``select`` (not its FROM/JOIN sources or CTEs)."""
        nested = {}
        source_nodes = set()
        from_ = arg(select, "from_", "from")
        if from_ is not None:
            source_nodes.add(id(from_.this))
        source_nodes |= {id(j.this) for j in select.args.get("joins") or []}
        with_ = arg(select, "with_", "with")
        for inner in select.find_all(exp.Select, exp.SetOperation):
            if inner is select or closest_select(inner) is not select:
                continue
            wrapper = inner.parent if isinstance(inner.parent, exp.Subquery) else inner
            if id(wrapper) in source_nodes or (with_ is not None and _inside(inner, with_)):
                continue
            nested[id(inner)] = self.query(inner, ctes, sources)
        return nested

    # ---- expressions -------------------------------------------------------------------------------------------
    def column_info(self, column: exp.Column, sources: dict[str, Relation]) -> ColInfo:
        relation = sources.get(column.table)
        if relation is None:
            return NONE
        return relation.columns.get(column.name, NONE)

    def expr_info(self, node: exp.Expression, sources, nested) -> ColInfo:
        node = node.this if isinstance(node, exp.Alias) else node
        if isinstance(node, exp.Column):
            return self.column_info(node, sources)
        if isinstance(node, exp.Count):
            return ColInfo(person=self._is_person_count(node, sources, nested))
        if isinstance(node, (exp.Select, exp.SetOperation, exp.Subquery)):
            inner = node.this if isinstance(node, exp.Subquery) else node
            relation = nested.get(id(inner))
            return _combine(relation.columns.values()) if relation else NONE
        info = NONE
        for child in node.iter_expressions():
            child_info = self.expr_info(child, sources, nested)
            info = info | replace(child_info, tenant=False, person=False)
        if isinstance(node, VALUE_AGGREGATES) and node.this is not None:
            info = replace(info, person=self.expr_info(node.this, sources, nested).person)
        return info

    def _is_person_count(self, count: exp.Count, sources, nested) -> bool:
        target = count.this
        if isinstance(target, exp.Distinct):
            return any(self.expr_info(e, sources, nested).phi for e in target.expressions)
        if target is not None and not isinstance(target, exp.Star) and self.expr_info(target, sources, nested).phi:
            return True
        return any(r.person_grain for r in sources.values())

    def _person_grain(self, select: exp.Select, sources, nested) -> bool:
        """One output row per person: grouped by a PHI column, or SELECT DISTINCT of PHI columns only."""
        group = select.args.get("group")
        if group is not None:
            return any(self.expr_info(e, sources, nested).phi for e in group.expressions)
        if select.args.get("distinct") is not None and select.expressions:
            return all(self.expr_info(e, sources, nested).phi for e in select.expressions)
        relations = list(sources.values())
        return (len(relations) == 1 and relations[0].person_grain and not _has_aggregate(select))

    # ---- predicates (GUARD-PHI-002, GUARD-TENANT-003) ----------------------------------------------------------
    def _check_predicates(self, select: exp.Select, sources, nested) -> None:
        for node in select.find_all(*COMPARISONS, exp.Func):
            if closest_select(node) is not select or isinstance(node, exp.AggFunc):
                continue
            if isinstance(node, COMPARISONS):
                self._comparison(node, sources, nested)
            else:
                self._function(node, sources, nested)

    def _comparison(self, node, sources, nested) -> None:
        if isinstance(node, exp.In):
            left, rights = node.this, list(node.expressions)
            if node.args.get("query") is not None:
                return
        elif isinstance(node, exp.Between):
            left, rights = node.this, [node.args.get("low"), node.args.get("high")]
        else:
            left, rights = node.this, [node.expression]
        for side, others in ((left, rights), *[(r, [left]) for r in rights]):
            if side is None or not all(o is not None and _literal_only(o) for o in others) or _literal_only(side):
                continue
            info = self.expr_info(side, sources, nested)
            tenant = any(self.column_info(c, sources).tenant for c in side.find_all(exp.Column))
            text = node.sql("duckdb")
            if info.phi:
                self.findings.append(Finding("GUARD-PHI-002", text))
            if tenant and self.scope is not None:
                negated = isinstance(node.parent, exp.Not)
                values = {lit.this for o in others for lit in o.find_all(exp.Literal)}
                if negated or not isinstance(node, (exp.EQ, exp.In)) or not values <= self.scope:
                    self.findings.append(Finding("GUARD-TENANT-003", text))
            break

    def _function(self, node: exp.Func, sources, nested) -> None:
        """f(phi_column, 'literal') anywhere, e.g. starts_with(member_id, 'm-00'): a lookup in disguise."""
        children = list(node.iter_expressions())
        has_literal = any(isinstance(c, exp.Literal) and c.is_string for c in children)
        if has_literal and any(isinstance(c, exp.Column) and self.column_info(c, sources).phi for c in children):
            self.findings.append(Finding("GUARD-PHI-002", node.sql("duckdb")))


def _combine(infos) -> ColInfo:
    out = NONE
    for info in infos:
        out = out | info
    return out


def _literal_only(node: exp.Expression) -> bool:
    """No column and no subquery anywhere below: a constant the user typed."""
    return node.find(exp.Column, exp.Select) is None and not isinstance(node, exp.Column)


def _has_aggregate(select: exp.Select) -> bool:
    return any(closest_select(a) is select for a in select.find_all(exp.AggFunc))


def _inside(node: exp.Expression, ancestor: exp.Expression) -> bool:
    parent = node.parent
    while parent is not None:
        if parent is ancestor:
            return True
        parent = parent.parent
    return False
