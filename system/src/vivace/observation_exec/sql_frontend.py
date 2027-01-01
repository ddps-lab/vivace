"""SQL name/type binding and reusable relation DAG construction.

The ordinary-only entrypoint keeps using the existing SQL executor. This
frontend handles temporal functions and relations that combine them with rows.
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import count
from time import perf_counter
import polars as pl
import sqlglot
from sqlglot import exp
from sqlglot.dialects.duckdb import DuckDB
from sqlglot.tokens import TokenType

from .algebra import NotAdmitted, expr, field, lit
from .relational import RelationalQuery
from .relational_sql import _bind
from .sql_types import ValueType, SQLExpr, NamedAggregate, RelationPlan, PreparedSQLQuery


class TemporalSQL(DuckDB):
    class Tokenizer(DuckDB.Tokenizer):
        KEYWORDS={**DuckDB.Tokenizer.KEYWORDS,
                  '#>=':TokenType.GTE,'#>':TokenType.GT,'#<=':TokenType.LTE,
                  '#<':TokenType.LT,'#=':TokenType.EQ,'#<>':TokenType.NEQ}


TEMPORAL_AGGS={'TAVG':'mean','TSUM':'sum','TCOUNT':'count','TMIN':'min','TMAX':'max','PERIODUNION':'period_union'}
ROW_AGGS={exp.Sum:'sum',exp.Count:'count',exp.Avg:'mean',exp.Min:'min',exp.Max:'max'}
BINARIES={exp.Add:'add',exp.Sub:'sub',exp.Mul:'mul',exp.Div:'div',
          exp.GT:'gt',exp.GTE:'ge',exp.LT:'lt',exp.LTE:'le',exp.EQ:'eq',exp.NEQ:'ne',
          exp.And:'and',exp.Or:'or'}
COMPARISONS={'gt','ge','lt','le','eq','ne','and','or'}


def function_name(node):
    return node.name.upper() if isinstance(node,exp.Anonymous) else node.sql_name().upper() if isinstance(node,exp.Func) else ''


def named(node,index=0):
    return node.alias_or_name or f'column_{index}'


def dependencies(*args):
    result=set()
    for arg in args:
        result.update(arg.type.dependencies)
        if arg.type.origin:
            result.add((arg.type.origin,arg.type.observation or field()))
    return tuple(sorted(result,key=repr))


def observation_expression(e):
    if e.type.observation is not None:return e.type.observation
    if e.op=='literal':return lit(e.args[0])
    if e.op in (*BINARIES.values(),'not'):
        children=tuple(observation_expression(a) for a in e.args)
        if all(a is not None for a in children):return expr(e.op,*children)
    return None


class SQLCompiler:
    def __init__(self, catalog, owner):
        self.catalog=catalog
        self.owner=owner
        self.serial=count()
        self.ctes={}
        self.aggregates={}
        self.all_nodes=[]
        self.sources={}

    def node(self,kind,inputs,columns,**arguments):
        result=RelationPlan(f'n{next(self.serial)}',kind,tuple(inputs),tuple(columns),arguments)
        self.all_nodes.append(result)
        return result

    def source(self,table):
        if isinstance(table,exp.Table) and isinstance(table.this,exp.Anonymous) and table.this.name.upper()=='TEMPORALTOPK':
            args=table.this.expressions
            if len(args) not in (4,5) or not isinstance(args[0],(exp.Column,exp.Identifier)) or any(not isinstance(a,exp.Literal) for a in args[1:]):
                raise NotAdmitted('SQL_RANK','Use temporalTopK(relation, value_column, identity_column, k, order)')
            name=args[0].name
            if name in self.ctes:base=self.ctes[name]
            elif name in self.catalog:
                if name not in self.sources:self.sources[name]=self.node('source',[],self.catalog[name].items(),name=name)
                base=self.sources[name]
            else:raise NotAdmitted('SQL_SOURCE','Unknown rank input '+name)
            value,key=args[1].this,args[2].this
            if value not in base.schema or base.schema[value].kind!='temporal' or key not in base.schema or base.schema[key].kind!='scalar':
                raise NotAdmitted('SQL_RANK','Rank requires a temporal score and scalar identity')
            if not args[3].is_int or int(args[3].this)<1:raise NotAdmitted('SQL_RANK','k must be a positive integer')
            order=args[4].this.lower() if len(args)==5 else 'asc'
            if order not in ('asc','desc') or 'rank' in base.schema:raise NotAdmitted('SQL_RANK','Invalid ordering or existing rank column')
            result=self.node('temporal_rank',[base],[*base.columns,('rank',ValueType('temporal',pl.Int64,time_dtype=base.schema[value].time_dtype))],
                             value=value,identity=key,k=int(args[3].this),descending=order=='desc')
        elif isinstance(table,exp.Subquery):
            result=self.select(table.this)
        elif isinstance(table,exp.Table) and isinstance(table.this,exp.Identifier):
            if table.db or table.catalog or any(v for k,v in table.args.items() if k not in ('this','alias','db','catalog')):
                raise NotAdmitted('SQL_SOURCE','Use a registered table without schema qualifiers or table modifiers')
            name=table.name
            if name in self.ctes:
                result=self.ctes[name]
            elif name in self.catalog:
                if name not in self.sources:
                    self.sources[name]=self.node('source',[],self.catalog[name].items(),name=name)
                result=self.sources[name]
            else:
                raise NotAdmitted('SQL_SOURCE','Unknown table: '+name)
        else:
            raise NotAdmitted('SQL_SOURCE','Use a named table, CTE, or SELECT subquery')
        alias=table.alias_or_name
        if table.args.get('alias') and table.args['alias'].args.get('columns'):
            raise NotAdmitted('SQL_ALIAS','Name output columns with SELECT aliases')
        if alias:
            result=self.node('rename',[result],[(alias+'.'+n,t) for n,t in result.columns],
                             mapping={n:alias+'.'+n for n,t in result.columns})
        return result

    def column(self,node,schema):
        key=node.sql(dialect='duckdb',identify=False)
        if node.table:
            key=node.table+'.'+node.name
            if key not in schema:
                raise NotAdmitted('SQL_COLUMN','Unknown column: '+key)
        else:
            candidates=[n for n in schema if n==node.name or n.rsplit('.',1)[-1]==node.name]
            if len(candidates)!=1:
                raise NotAdmitted('SQL_COLUMN','Unknown or ambiguous column: '+node.name)
            key=candidates[0]
        return SQLExpr('column',(key,),schema[key])

    def expression(self,node,schema,agg_references=None):
        agg_references=agg_references or {}
        key=node.sql(dialect='duckdb')
        if key in agg_references:
            name,typ=agg_references[key]
            return SQLExpr('column',(name,),typ)
        if isinstance(node,(exp.Alias,exp.Paren)):
            return self.expression(node.this,schema,agg_references)
        if isinstance(node,exp.Column):
            return self.column(node,schema)
        if isinstance(node,exp.Literal):
            value=node.this if node.is_string else float(node.this) if any(c in node.this.lower() for c in '.e') else int(node.this)
            return SQLExpr('literal',(value,),ValueType(dtype=pl.String if node.is_string else pl.Float64 if isinstance(value,float) else pl.Int64))
        if isinstance(node,exp.Boolean):
            return SQLExpr('literal',(node.this,),ValueType(dtype=pl.Boolean))
        if isinstance(node,exp.Null):
            return SQLExpr('literal',(None,),ValueType(dtype=pl.Null))
        if isinstance(node,exp.In):
            bound=self.expression(node.this,schema,agg_references)
            items=tuple(self.expression(n,schema,agg_references) for n in node.expressions)
            if bound.type.kind!='scalar' or node.args.get('query') or not items or any(x.op!='literal' for x in items):
                raise NotAdmitted('SQL_IN','Use a scalar value and an explicit nonempty literal list')
            return SQLExpr('in',(bound,tuple(x.args[0] for x in items)),ValueType(dtype=pl.Boolean,dependencies=dependencies(bound)))
        op=BINARIES.get(type(node))
        if op:
            args=tuple(self.expression(n,schema,agg_references) for n in (node.this,node.expression))
            temporal=[a for a in args if a.type.kind=='temporal']
            if any(a.type.kind=='periods' for a in args):
                raise NotAdmitted('SQL_TYPE','Period sets use period functions')
            dtype=pl.Boolean if op in COMPARISONS else pl.Float64
            time_dtype=temporal[0].type.time_dtype if temporal else None
            typ=ValueType('temporal' if temporal else 'scalar',dtype,dependencies=dependencies(*args),time_dtype=time_dtype)
            origins={a.type.origin for a in temporal if a.type.origin}
            formulas=tuple(observation_expression(a) for a in args)
            if temporal and len(origins)==1 and all(a is not None for a in formulas):
                obs=expr(op,*formulas)
                typ=ValueType('temporal',dtype,next(iter(origins)),obs,
                              tuple(d for d in dependencies(*args) if d[0] not in origins),time_dtype)
            return SQLExpr(op,args,typ)
        if isinstance(node,exp.Not):
            arg=self.expression(node.this,schema,agg_references)
            typ=ValueType(arg.type.kind,pl.Boolean,arg.type.origin,
                          expr('not',arg.type.observation) if arg.type.observation is not None else None,arg.type.dependencies,arg.type.time_dtype)
            return SQLExpr('not',(arg,),typ)
        if isinstance(node,exp.Neg):
            return self.expression(exp.Mul(this=exp.Literal.number(-1),expression=node.this),schema,agg_references)
        if isinstance(node,exp.Is) and isinstance(node.expression,exp.Null):
            arg=self.expression(node.this,schema,agg_references)
            return SQLExpr('is_null',(arg,),ValueType(dtype=pl.Boolean,dependencies=dependencies(arg)))
        if isinstance(node,exp.Cast):
            arg=self.expression(node.this,schema,agg_references)
            types={'INT':pl.Int32,'BIGINT':pl.Int64,'INT128':pl.Int128,'DOUBLE':pl.Float64,
                   'FLOAT':pl.Float32,'TEXT':pl.String,'VARCHAR':pl.String,'BOOLEAN':pl.Boolean,
                   'DATE':pl.Date,'TIMESTAMP':pl.Datetime('us')}
            typ=types.get(node.to.this.name)
            if arg.type.kind!='scalar' or typ is None:
                raise NotAdmitted('SQL_CAST','Unsupported cast in a mixed query')
            return SQLExpr('cast',(arg,typ),ValueType(dtype=typ,dependencies=dependencies(arg)))
        name=function_name(node)
        if name=='ATPERIODS':
            args=tuple(self.expression(a,schema,agg_references) for a in node.expressions)
            if len(args)!=2 or args[0].type.kind not in ('temporal','periods') or args[1].type.kind!='periods':
                raise NotAdmitted('SQL_TYPE','atPeriods takes a temporal value and a period set')
            return SQLExpr('atperiods',args,ValueType(args[0].type.kind,args[0].type.dtype,
                           dependencies=dependencies(*args),time_dtype=args[0].type.time_dtype))
        if name in ('PERIODMINUS','PERIODINTERSECTION','PERIODMERGE','ISEMPTY','EVER'):
            args=tuple(self.expression(a,schema,agg_references) for a in node.expressions)
            unary=name in ('ISEMPTY','EVER')
            kind='temporal' if name=='EVER' else 'periods'
            if len(args)!=(1 if unary else 2) or any(a.type.kind!=kind for a in args):
                raise NotAdmitted('SQL_TYPE',name+' has incompatible period/Boolean arguments')
            if name=='EVER' and args[0].type.dtype!=pl.Boolean:raise NotAdmitted('SQL_TYPE','ever takes a temporal Boolean')
            return SQLExpr(name.lower(),args,ValueType('scalar' if unary else 'periods',pl.Boolean,dependencies=dependencies(*args),time_dtype=None if unary else args[0].type.time_dtype))
        if name in ('GREATEST','LEAST'):
            values=[node.this,*node.expressions] if not isinstance(node,exp.Anonymous) else node.expressions
            args=tuple(self.expression(a,schema,agg_references) for a in values)
            if len(args)<2 or any(a.type.kind!='scalar' for a in args):raise NotAdmitted('SQL_TYPE',name+' takes scalar values')
            return SQLExpr(name.lower(),args,ValueType(dtype=args[0].type.dtype,dependencies=dependencies(*args)))
        if name in ('WHENTRUE','TWAVG','DURATION','INTEGRAL','PERIODCONTAINS'):
            args=tuple(self.expression(a,schema,agg_references) for a in node.expressions)
            if len(args)!=(2 if name=='PERIODCONTAINS' else 1):
                raise NotAdmitted('SQL_ARITY','Wrong arity for '+name)
            if not args or args[0].type.kind not in ('temporal','periods'):
                raise NotAdmitted('SQL_TYPE',name+' requires a temporal value or period set')
            if name=='WHENTRUE':
                if len(args)!=1 or args[0].type.dtype!=pl.Boolean:
                    raise NotAdmitted('SQL_TYPE','whenTrue requires one temporal Boolean')
                typ=ValueType('periods',pl.Boolean,args[0].type.origin,args[0].type.observation,args[0].type.dependencies,args[0].type.time_dtype)
            else:
                typ=ValueType(dtype=pl.Boolean if name=='PERIODCONTAINS' else pl.Float64,dependencies=dependencies(*args))
            return SQLExpr(name.lower(),args,typ)
        if isinstance(node,exp.Coalesce):
            args=tuple(self.expression(a,schema,agg_references) for a in (node.this,*node.expressions))
            return SQLExpr('coalesce',args,ValueType(args[0].type.kind,args[0].type.dtype,dependencies=dependencies(*args)))
        raise NotAdmitted('SQL_EXPRESSION','Unsupported expression in mixed temporal SQL: '+node.sql())

    def select(self,tree):
        if isinstance(tree,exp.Subquery):
            return self.select(tree.this)
        if not isinstance(tree,exp.Select):
            raise NotAdmitted('SQL_RELATION','Mixed queries currently use SELECT/CTE relation nodes')
        allowed={'expressions','from_','joins','where','group','having','order','limit','with_','distinct','kind'}
        if any(v for k,v in tree.args.items() if k not in allowed):
            raise NotAdmitted('SQL_CLAUSE','Unsupported clause in mixed temporal SQL')
        if tree.args.get('kind'):
            raise NotAdmitted('SQL_CLAUSE','SELECT modifiers are not admitted in mixed queries')
        if tree.args.get('distinct') and tree.args['distinct'].args.get('on'):
            raise NotAdmitted('SQL_DISTINCT','DISTINCT ON is not admitted in mixed queries')
        if tree.args.get('group') and any(v for k,v in tree.args['group'].args.items() if k!='expressions'):
            raise NotAdmitted('SQL_GROUP','Grouping sets are not admitted in mixed queries')
        local=dict(self.ctes)
        with_=tree.args.get('with_')
        if with_:
            if with_.args.get('recursive'):
                raise NotAdmitted('SQL_CTE','Recursive CTEs are not admitted')
            for cte in with_.expressions:
                if cte.args.get('alias') and cte.args['alias'].args.get('columns'):
                    raise NotAdmitted('SQL_CTE','Name CTE output columns with SELECT aliases')
                self.ctes[cte.alias_or_name]=self.select(cte.this)
        from_=tree.args.get('from_')
        if from_ is None:
            raise NotAdmitted('SQL_SOURCE','Mixed temporal queries require a relation')
        relation=self.source(from_.this)
        for join in tree.args.get('joins',[]):
            if isinstance(join.this,exp.Unnest):
                unnest=join.this
                if len(unnest.expressions)!=1 or join.args.get('side') or join.args.get('on') or unnest.args.get('offset'):
                    raise NotAdmitted('SQL_UNNEST','Use CROSS JOIN UNNEST(periods) AS alias(start,end)')
                value=self.expression(unnest.expressions[0],relation.schema)
                if value.type.kind not in ('periods','temporal'):raise NotAdmitted('SQL_UNNEST','UNNEST expands period or temporal components')
                alias=unnest.args.get('alias');names=[c.name for c in alias.args.get('columns',[])] if alias else []
                expected=2 if value.type.kind=='periods' else 3
                if not alias or len(names)!=expected or len(set(names))!=expected:
                    raise NotAdmitted('SQL_UNNEST','Name start/end and, for a temporal value, its value column')
                names=[alias.name+'.'+n for n in names]
                if any(n in relation.schema for n in names):raise NotAdmitted('SQL_ALIAS','Period expansion column collision')
                dtype=value.type.time_dtype or pl.Int64
                columns=[(n,ValueType(dtype=dtype if i<2 else value.type.dtype)) for i,n in enumerate(names)]
                relation=self.node('period_unnest',[relation],[*relation.columns,*columns],
                                    expression=value,names=names)
                continue
            if join.args.get('kind') not in (None,'','INNER','CROSS'):
                raise NotAdmitted('SQL_JOIN','Unsupported join kind in a mixed query')
            right=self.source(join.this)
            schema={**relation.schema,**right.schema}
            if len(schema)!=len(relation.columns)+len(right.columns):
                raise NotAdmitted('SQL_ALIAS','Join inputs require distinct aliases')
            on=join.args.get('on')
            kind=(join.args.get('side') or 'inner').lower()
            if kind not in ('inner','left'):
                raise NotAdmitted('SQL_JOIN','Mixed queries support inner and left joins')
            if on is None:
                if kind=='left':raise NotAdmitted('SQL_JOIN','Left joins need an equality condition')
                kind='cross';predicate=SQLExpr('literal',(True,),ValueType(dtype=pl.Boolean))
            else:predicate=self.expression(on,schema)
            relation=self.node('join',[relation,right],schema.items(),predicate=predicate,how=kind)
        where=tree.args.get('where')
        if where:
            relation=self.node('filter',[relation],relation.columns,predicate=self.expression(where.this,relation.schema))
        aggregate_nodes=[]
        for element in [*tree.expressions,*([tree.args['having'].this] if tree.args.get('having') else [])]:
            for n in element.walk():
                if type(n) in ROW_AGGS or function_name(n) in TEMPORAL_AGGS:
                    if not any(n.sql()==old.sql() for old in aggregate_nodes):
                        aggregate_nodes.append(n)
        refs={}
        if aggregate_nodes or tree.args.get('group'):
            groups=[]
            for n in (tree.args['group'].expressions if tree.args.get('group') else []):
                if not isinstance(n,exp.Column):
                    raise NotAdmitted('SQL_GROUP','Group keys must currently be named scalar columns')
                bound=self.column(n,relation.schema)
                if bound.type.kind not in ('scalar','periods'):
                    raise NotAdmitted('SQL_GROUP','Group keys must be scalar values or canonical period sets')
                groups.append((bound.args[0],bound))
            aggs=[];shared={}
            for i,n in enumerate(aggregate_nodes):
                fn=TEMPORAL_AGGS.get(function_name(n))
                temporal=fn is not None
                fn=fn or ROW_AGGS[type(n)]
                if temporal and len(n.expressions)!=1:
                    raise NotAdmitted('SQL_ARITY','Temporal aggregates take exactly one input value')
                argument=n.expressions[0] if temporal and n.expressions else n.this
                if isinstance(argument,exp.Star):
                    bound=SQLExpr('literal',(1,),ValueType(dtype=pl.Int64));fn='count_all'
                else:
                    bound=self.expression(argument,relation.schema)
                if fn=='period_union' and bound.type.kind!='periods':
                    raise NotAdmitted('SQL_AGGREGATE','periodUnion takes a period set')
                if temporal != (bound.type.kind=='temporal' or (fn in ('count','period_union') and bound.type.kind=='periods')):
                    raise NotAdmitted('SQL_AGGREGATE','Use temporal aggregates on temporal columns and ordinary aggregates on scalar columns')
                signature=(fn,bound)
                if signature in shared:
                    aggregate=shared[signature]
                    refs[n.sql(dialect='duckdb')]=(aggregate.name,aggregate.type)
                    continue
                origin=f'agg{next(self.serial)}'
                dtype=pl.Float64 if fn=='mean' else pl.Int64 if fn in ('count','count_all') or (fn=='sum' and bound.type.dtype==pl.Boolean) else bound.type.dtype
                typ=ValueType('periods' if fn=='period_union' else 'temporal' if temporal else 'scalar',dtype,
                              origin if temporal and fn!='period_union' else None,
                              field() if temporal and fn!='period_union' else None,dependencies(bound),bound.type.time_dtype)
                name=f'__v_agg_{i}'
                aggregate=NamedAggregate(name,fn,bound,typ,origin)
                shared[signature]=aggregate
                aggs.append(aggregate);self.aggregates[origin]=aggregate
                refs[n.sql(dialect='duckdb')]=(name,typ)
            relation=self.node('aggregate',[relation],[(n,e.type) for n,e in groups]+[(a.name,a.type) for a in aggs],groups=groups,aggregates=aggs)
        if tree.args.get('having'):
            predicate=self.expression(tree.args['having'].this,relation.schema,refs)
            relation=self.node('filter',[relation],relation.columns,predicate=predicate)
        expressions=[]
        for i,n in enumerate(tree.expressions):
            if isinstance(n,exp.Star):
                expressions.extend((name.rsplit('.',1)[-1],SQLExpr('column',(name,),t)) for name,t in relation.columns)
            else:
                expressions.append((named(n,i),self.expression(n,relation.schema,refs)))
        names=[n for n,e in expressions]
        if len(names)!=len(set(names)) or any(n.startswith('__v_') for n in names):
            raise NotAdmitted('SQL_ALIAS','Projected columns need distinct nonreserved names')
        relation=self.node('project',[relation],[(n,e.type) for n,e in expressions],expressions=expressions)
        if tree.args.get('distinct'):
            relation=self.node('distinct',[relation],relation.columns)
        if tree.args.get('order'):
            order=[]
            for n in tree.args['order'].expressions:
                order.append((self.expression(n.this,relation.schema),bool(n.args.get('desc')),not n.args.get('nulls_first',False)))
            relation=self.node('sort',[relation],relation.columns,order=order)
        if tree.args.get('limit'):
            if tree.args['limit'].args.get('limit_options'):
                raise NotAdmitted('SQL_LIMIT','Use an ordinary row-count LIMIT')
            n=tree.args['limit'].expression
            if not isinstance(n,exp.Literal) or not n.is_int or int(n.this)<0:
                raise NotAdmitted('SQL_LIMIT','LIMIT needs a nonnegative integer')
            relation=self.node('limit',[relation],relation.columns,count=int(n.this))
        self.ctes=local
        return relation


def requirements(root):
    """Propagate actual consumers through aliases/CTEs before selecting a state.

    Value lineage tracks the aggregate and a supported scalar observation. A
    full value requested by any consumer dominates reductions for shared state.
    """
    needs={}
    seen=set()
    def demand(t):
        for origin,observation in t.dependencies:
            needs.setdefault(origin,set()).add(observation)
        if t.origin:
            needs.setdefault(t.origin,set()).add(t.observation or field())
    def expr_demand(e):
        if e.type.origin:
            demand(e.type)
            return
        for child in e.args:
            if isinstance(child,SQLExpr):
                expr_demand(child)
    def visit(node,columns):
        key=(node.id,tuple(sorted(columns)))
        if key in seen:return
        seen.add(key)
        if node.kind=='project':
            for name,e in node.arguments['expressions']:
                if name in columns:expr_demand(e)
        elif node.kind=='filter':expr_demand(node.arguments['predicate'])
        elif node.kind=='join':expr_demand(node.arguments['predicate'])
        elif node.kind=='aggregate':
            for a in node.arguments['aggregates']:
                if a.name in columns and a.type.kind=='scalar':expr_demand(a.argument)
        # Lineage is retained in projected schemas. Internal projections do not
        # demand full temporal values merely by naming a CTE output.
        for child in node.inputs:
            visit(child,set())
    for name,t in root.columns:demand(t)
    visit(root,set(root.schema))
    return {origin:tuple(sorted(values,key=repr)) for origin,values in needs.items()}


def compile_query(sql,catalog,owner,window,tree=None,*,policy='vivace'):
    from .sql_temporal import prepare_kernel
    if policy not in ('root','local_full_state','vivace'):
        raise NotAdmitted('SQL_POLICY','Use root, local_full_state, or vivace')
    started=perf_counter()
    if tree is None:
        trees=sqlglot.parse(sql,read=TemporalSQL)
        if len(trees)!=1:
            raise NotAdmitted('ROW_READ_ONLY','Execute one analytical query')
        tree=trees[0]
    compiler=SQLCompiler(catalog,owner)
    try:
        root=compiler.select(tree)
    except NotAdmitted:
        # Reuse the verified ordinary Polars SQL compiler at a complete
        # relation boundary. Query syntax decides this boundary; labels and
        # query IDs never enter the executable plan.
        from sqlglot.optimizer.scope import traverse_scope
        names=sorted({source.name for scope in traverse_scope(tree)
                      for source in scope.sources.values() if isinstance(source,exp.Table)})
        if not names or any(name not in catalog or any(t.kind!='scalar' for t in catalog[name].values()) for name in names):
            raise
        from .relational import RelationalQuery
        from .relational_sql import compile_sql
        schemas={n:{c:t.dtype for c,t in catalog[n].items()} for n in names}
        native_sql=compile_sql(RelationalQuery(sql),schemas)
        frames={n:pl.DataFrame(schema=s).lazy() for n,s in schemas.items()}
        with pl.SQLContext(frames,register_globals=False,eager=False) as context:
            result_schema=context.execute(native_sql).collect_schema()
        compiler=SQLCompiler(catalog,owner)
        inputs=[compiler.node('source',[],catalog[n].items(),name=n) for n in names]
        root=compiler.node('native_relation',inputs,
                [(n,ValueType(dtype=t)) for n,t in result_schema.items()],
                sql=native_sql,tables=names)
    from .sql_liveness import prune
    root=prune(root)
    demand=requirements(root)
    live_aggregates=set()
    def collect(node):
        if node.kind=='aggregate':live_aggregates.update(a.origin for a in node.arguments['aggregates'])
        for child in node.inputs:collect(child)
    collect(root)
    kernels={}
    for origin,aggregate in compiler.aggregates.items():
        if origin not in live_aggregates:continue
        if aggregate.type.kind!='temporal':continue
        observations=demand.get(origin,(field(),))
        if policy!='vivace' or field() in observations or aggregate.function in ('min','max'):
            observations=()
        kernels[origin]=prepare_kernel(aggregate.function,observations,window)
    return PreparedSQLQuery(sql,root,owner,demand,kernels,perf_counter()-started,policy)
