#!/usr/bin/env python3
"""CalVX 的 ODS 记录（`mlirformat tblgen --dump-json`）⇒ src/proto/isatbl.rs（`make gen` 调用）。

每条 CalVX op 一条虚拟指令：名字、结果、操作数、参数、区域、后继；编号照 opcodes.txt（只追加，删掉的 op 照旧占号）。
每条指令的文档（`cargo doc` 里 `Opcode` 的变体，complier/calvx-definition 发布的就是它）：.cvx 写法（照
CVX.md：`助记符  结果 = 操作数, 后继, 参数`）、槽位表（元数、类型 / 属性约束）、特性；
ODS 的 description 在 MLIR 侧的 op 结构体上（mlirformat ≥ 0.4.2 的 tblgen 写进 src/proto/ops.rs），这里链过去。
元数照 ODS 的类：Variadic / VariadicRegion / VariadicSuccessor ⇒ Many，Optional ⇒ Opt；
属性 isOptional 或带缺省值 ⇒ Opt。结果与操作数槽带类型约束的种类（`Kind`）：td 的 tile / view / 地址 / 标量约束与 index、i1
（KIND）照名字，无名并集照成员（UNION），AnyType ⇒ Any，认不出的报错；每条指令另带要同一类型的槽（`same_type`，ODS 的
AllTypesMatch、SameOperandsAndResultType）。静态检查（src/emu/verify.rs）按这两样查寄存器的类型。
另出两张表，读入按它们查名字（src/asm/obj.rs 的 Imm::check）：td/Enums.td 每个枚举的名字（ENUMS），numeric_env 的字段（NUMERIC_ENV）；
再出一张标量寄存器收的元素（SCALAR_ELEMS，td/Base.td 的 CalVX_Scalar 展开成 ODS 的类型定义名），静态检查按它查标量的元素。

    mlirformat tblgen td/Ops.td -I td -I <mlir/include> --dump-json | python3 gen.py src/proto/isatbl.rs
"""

import json
import sys
from pathlib import Path

DIALECT = "CalVX_Dialect"
# ⭐ 编号表 opcodes.txt（入仓）：一行一条「ODS 记录名 助记符」，行号 = opcode。只追加：ODS 里新出现的 op 按记录名排好接在表尾
# （写回文件）；表里有、ODS 里没了的 = 删掉的 op，编号照旧占着（Opcode 跳过它，后面的不前移 ⇒ 已有的 .cvxo 照旧解码；这个号解码成错）。
OPCODES = Path(__file__).resolve().parent / "opcodes.txt"
PREFIX = "CalVX_"
MANY = {"Variadic", "VariadicRegion", "VariadicSuccessor"}
# 参数槽的属性（ODS 的基础属性定义）⇒ 汇编里的立即数种类（`Param`）；方言的枚举属性（EnumAttr）⇒ Enum(它的助记符)
PARAM = {
    "BoolAttr": "Bool",
    "UnitAttr": "Unit",
    "StrAttr": "Str",
    "SymbolNameAttr": "Str",
    "FlatSymbolRefAttr": "Sym",
    "I32Attr": "I32",
    "I64Attr": "I64",
    "F32Attr": "F32",
    "DenseI64ArrayAttr": "Ints",
    "TypedAttrInterface": "Typed",
    "TypeAttr": "Type",
}
# 结果 / 操作数槽的类型约束（td/Types.td、Base.td 的 CalVX_*，内建的 index、i1）⇒ 静态检查按它查寄存器类型的种类（`Kind`）；
# AnyType ⇒ Any（不查）。td 里就地写的无名并集（AnyTypeOf<[…]>）照成员查 UNION。两处都没有的约束 ⇒ gen.py 报错：td 加了新约束，
# 先在这里定它查什么，不默默当成不查。
KIND = {
    "CalVX_VCache": "VCache",
    "CalVX_MCache": "MCache",
    "CalVX_View": "View",
    "CalVX_ViewOrVCache": "ViewOrVCache",
    "CalVX_VCacheOrScalar": "VCacheOrScalar",
    "CalVX_Ptr": "Ptr",
    "CalVX_DdrPtr": "DdrPtr",
    "CalVX_RamPtr": "RamPtr",
    "CalVX_Scalar": "Scalar",
    "Index": "Index",
    "I1": "I1",
    "AnyType": "Any",
}
UNION = {("I32", "Index"): "I32OrIndex"}
# 要同一类型的槽：ODS 的 AllTypesMatch（values 列出的槽）、SameOperandsAndResultType（全部操作数与结果）。别的类型谓词特性 ⇒ 报错
SAME_TYPE = "SameOperandsAndResultType"
# 标量寄存器的类型约束：展开成它收的元素（SCALAR_ELEMS）
SCALAR = "CalVX_Scalar"
# 读入按 td 查名字的两张表：方言的枚举（td/Enums.td 的 CalVX_Enum）、numeric_env 的字段（td/Attrs.td 的 NumericEnv 的参数）
ENUM = "CalVX_Enum"
NUMERIC_ENV = "CalVX_NumericEnvAttr"


class Records:
    def __init__(self, records: dict) -> None:
        self.records = records

    def superclasses(self, name: str) -> list[str]:
        return self.records[name].get("!superclasses", [])

    def is_attr(self, name: str) -> bool:
        return "Attr" in self.superclasses(name)

    def arity(self, name: str) -> str:
        classes = set(self.superclasses(name))
        record = self.records[name]
        if "Attr" in classes:
            optional = record.get("isOptional") == 1 or bool(record.get("defaultValue"))
            return "Opt" if optional else "One"
        if classes & MANY:
            return "Many"
        return "Opt" if "Optional" in classes else "One"

    def param(self, name: str) -> str:
        """属性定义 ⇒ 立即数种类：剥掉 OptionalAttr / DefaultValuedAttr 一类的包装，看基础属性；认不出的 ⇒ Any。"""
        record = self.records[name]
        base = record.get("baseAttr")
        base = base["def"] if isinstance(base, dict) else name
        if base in PARAM:
            return PARAM[base]
        if "EnumAttr" in self.superclasses(base):
            return f"Enum({self.records[base]['mnemonic']})"
        if "TypeAttrBase" in self.superclasses(base) or "TypeAttrOf" in self.records[base].get("!name", ""):
            return "Type"
        return "Any"

    def kind(self, name: str) -> str:
        """结果 / 操作数的类型约束 ⇒ Kind：Variadic / Optional 看元素的约束；无名并集照成员（UNION）；认不出 ⇒ 报错。"""
        base = self.records[name].get("baseType")
        name = base["def"] if isinstance(base, dict) else name
        members = tuple(t["def"] for t in self.records[name].get("allowedTypes", []))
        if name in KIND or members in UNION:
            return KIND.get(name) or UNION[members]
        raise SystemExit(f"gen.py：类型约束 {name}（{self.constraint(name)}）没有对应的 Kind，先在 KIND / UNION 里定它查什么")

    def elems(self, name: str) -> list[str]:
        """类型约束（AnyTypeOf 的树）⇒ 收的元素类型，ODS 的类型定义名；I<4> 这类无名的照类与位宽写成 I4；认不出 ⇒ 报错。"""
        record = self.records[name]
        if "AnyTypeOf" in self.superclasses(name):
            return [e for t in record["allowedTypes"] for e in self.elems(t["def"])]
        width = next((f"{c}{record['bitwidth']}" for c in ("UI", "SI", "I", "F") if c in self.superclasses(name) and "bitwidth" in record), None)
        if width or not record.get("!anonymous"):
            return [width or name]
        raise SystemExit(f"gen.py：{name}（{self.constraint(name)}）认不出是哪种元素")

    @staticmethod
    def quoted(names: list[str]) -> str:
        return ", ".join(f'"{n}"' for n in names)

    def same_type(self, op: dict) -> str:
        """要同一类型的槽（AllTypesMatch 的 values；SameOperandsAndResultType ⇒ 全部操作数与结果），一组一项。"""
        groups = []
        for t in op.get("traits", []):
            classes = set(self.superclasses(t["def"]))
            if "AllTypesMatch" in classes:
                groups.append(self.records[t["def"]]["values"])
            elif t["def"] == SAME_TYPE:
                groups.append([n for a, n in op["arguments"]["args"] if not self.is_attr(a["def"])] + [n for _, n in op["results"]["args"]])
            elif "PredOpTrait" in classes or t["def"].startswith("Same"):
                raise SystemExit(f"gen.py：{op['opName']} 的特性 {t['def']} 还不会生成检查")
        return ", ".join(f"[{', '.join(g)}]" for g in groups)

    def slots(self, dag: dict, attrs: bool | None = None, kinds: bool = False) -> str:
        """一个 dag（ins / outs / region / successor）⇒ 按次序的槽；attrs 选属性还是非属性（属性槽带立即数种类）；
        kinds：结果与操作数槽带类型约束的种类。"""
        def tail(d: str) -> str:
            return f": {self.param(d)}" if attrs else f": {self.kind(d)}" if kinds else ""

        return ", ".join(
            f"{self.arity(arg['def'])} {name}{tail(arg['def'])}"
            for arg, name in dag["args"]
            if attrs is None or attrs == self.is_attr(arg["def"])
        )

    def constraint(self, name: str) -> str:
        """类型 / 属性约束的说明：ODS 的 summary；包装（OptionalAttr …）看基础属性；都没有 ⇒ 定义名。"""
        record = self.records[name]
        base = record.get("baseAttr")
        if not record.get("summary") and isinstance(base, dict):
            return self.constraint(base["def"])
        text = record.get("summary", "").strip() or name.removeprefix(PREFIX)
        return " ".join(text.split()).replace("|", "\\|")

    def traits(self, op: dict) -> list[str]:
        """有名字的特性 / 接口（`Pure`、`IsTerminator`、`MemoryEffectOpInterface` …）。"""
        names = []
        for t in op.get("traits", []):
            record = self.records[t["def"]]
            name = record.get("trait") or record.get("cppInterfaceName") or t["def"]
            name = name.removesuffix("::Trait").removesuffix("::Impl")
            if not name.startswith("anonymous_") and name not in names:
                names.append(name)
        return names

    def doc(self, name: str) -> list[str]:
        """⭐ 一条指令的文档：标题、MLIR 侧的 op、.cvx 写法、槽位表、特性。"""
        op = self.records[name]
        ty = name.removeprefix(PREFIX)
        args = op["arguments"]["args"]
        groups = [
            ("结果", [(a, n) for a, n in op["results"]["args"]]),
            ("操作数", [(a, n) for a, n in args if not self.is_attr(a["def"])]),
            ("后继", [(a, n) for a, n in op["successors"]["args"]]),
            ("参数", [(a, n) for a, n in args if self.is_attr(a["def"])]),
            ("区域", [(a, n) for a, n in op["regions"]["args"]]),
        ]
        summary = " ".join(op.get("summary", "").split())
        lines = [summary or f"`calvx.{op['opName']}`", ""]
        lines.append(f"MLIR：`calvx.{op['opName']}` ⇔ [`{ty}`](crate::{ty})（ODS 的完整定义、例子都在那里）。")
        # .cvx（照 CVX.md §5）：助记符  结果 = 操作数, 后继, 参数；Opt ⇒ `x?`，Many ⇒ `x…`；
        # 名为 `<后继>_operands` 的操作数挂在后继上；非 One 的寄存器槽不止一个 ⇒ 每槽一项 `(x…)`；参数全按位置
        def mark(a: dict, n: str) -> str:
            return {"Many": f"{n}…", "Opt": f"{n}?"}.get(self.arity(a["def"]), n)

        def regs(g: list) -> list[str]:
            flat = sum(self.arity(a["def"]) != "One" for a, _ in g) <= 1
            return [mark(a, n) if flat or self.arity(a["def"]) == "One" else f"({mark(a, n)})" for a, n in g]

        succ = {n for _, n in groups[2][1]}
        attached = {n: n.removesuffix("_operands") for _, n in groups[1][1] if n.removesuffix("_operands") in succ and n.endswith("_operands")}
        on_succ = {s: o for o, s in attached.items()}
        lhs = regs(groups[0][1])
        rhs = regs([(a, n) for a, n in groups[1][1] if n not in attached])
        rhs += [f"L{n}" + (f"({on_succ[n]}…)" if n in on_succ else "") for _, n in groups[2][1]]
        rhs += [mark(a, n) for a, n in groups[3][1]]
        body = (", ".join(lhs) + (" = " if rhs else "")) if lhs else ""
        line = f"{op['opName']:<12} {body}{', '.join(rhs)}".rstrip()
        lines += ["", "```text", line]
        for _, n in groups[4][1]:
            lines += [".region        // " + n, "    …", ".end"]
        lines += ["```", ""]
        rows = [(k, n, self.arity(a["def"]), (self.param(a["def"]) + "：" if k == "参数" else "") + self.constraint(a["def"])) for k, g in groups for a, n in g]
        if rows:
            lines += ["| 槽 | 名字 | 元数 | 约束 |", "| --- | --- | --- | --- |"]
            lines += [f"| {k} | `{n}` | {r} | {c} |" for k, n, r, c in rows]
            lines.append("")
        if traits := self.traits(op):
            lines.append("特性：" + "、".join(f"`{t}`" for t in traits) + "。")
        while lines and not lines[-1]:
            lines.pop()
        return lines

    def ops(self) -> list[str]:
        return sorted(o for o in self.records["!instanceof"]["Op"] if self.records[o]["opDialect"]["def"] == DIALECT)

    @staticmethod
    def const(name: str) -> str:
        """枚举的定义名 ⇒ Rust 常量名：CalVX_RoundingMode ⇒ ROUNDING_MODE。"""
        return "".join(f"_{c}" if c.isupper() and i else c for i, c in enumerate(name.removeprefix(PREFIX))).upper()

    def enums(self) -> list[str]:
        """⭐ 方言的每个枚举一个常量：EnumAttr 的助记符（没有 EnumAttr 的 ⇒ None）、各值的名字（`I32EnumAttrCase` 的串，按值）。"""
        attrs = {self.records[a]["enum"]["def"]: self.records[a]["mnemonic"] for a in self.records["!instanceof"]["EnumAttr"]}
        enums = sorted(self.records["!instanceof"][ENUM])
        out = []
        for name in enums:
            record = self.records[name]
            cases = sorted((self.records[c["def"]] for c in record["enumerants"]), key=lambda c: c["value"])
            attr = f'Some("{attrs[name]}")' if name in attrs else "None"
            names = ", ".join(f'"{c["str"]}"' for c in cases)
            out += [
                f"/// td/Enums.td 的 {name}：{record['summary']}。",
                f"const {self.const(name)}: EnumInfo = EnumInfo {{ attr: {attr}, names: &[{names}] }};",
            ]
        out += [
            "",
            "/// td/Enums.td 的全部枚举（按定义名）。",
            f"pub(crate) const ENUMS: &[EnumInfo] = &[{', '.join(self.const(n) for n in enums)}];",
        ]
        return out

    def fields(self, name: str) -> list[str]:
        """⭐ 方言属性的参数 ⇒ Field：名字、取值（本方言的枚举，按 C++ 类型认 / bool）、能不能缺（DefaultValuedParameter / OptionalParameter）。"""
        enums = {self.records[e]["cppType"]: self.const(e) for e in self.records["!instanceof"][ENUM]}
        out = []
        for arg, field in self.records[name]["parameters"]["args"]:
            ty = self.records[arg["def"]]["cppType"]
            if ty == "bool":
                value = "FieldValue::Bool"
            elif ty in enums:
                value = f"FieldValue::Enum({enums[ty]})"
            else:
                raise SystemExit(f"gen.py：{name} 的参数 {field} 是 {ty}，还不会生成")
            optional = bool({"DefaultValuedParameter", "OptionalParameter"} & set(self.superclasses(arg["def"])))
            out.append(f'    Field {{ name: "{field}", value: {value}, optional: {str(optional).lower()} }},')
        return out

    def emit(self) -> str:
        out = [
            "//! @generated by gen.py from td/Ops.td. ⛔ Do not edit: `make gen`.",
            "isa! {",
        ]
        ops = self.ops()
        table = [line.split() for line in OPCODES.read_text(encoding="utf-8").splitlines() if line.strip()]
        listed = {name for name, _ in table}
        table += [[name, self.records[name]["opName"]] for name in sorted(set(ops) - listed)]
        OPCODES.write_text("".join(f"{name} {m}\n" for name, m in table), encoding="utf-8")
        reserved = [(code, m) for code, (name, m) in enumerate(table) if name not in ops]
        for code, (name, mnemonic) in enumerate(table):
            if name not in ops:
                out.append(f"    // {code}：保留（删掉的 {mnemonic}）")
                continue
            op = self.records[name]
            ty = name.removeprefix(PREFIX)
            traits = {t["def"] for t in op.get("traits", [])}
            out += [f"    ///{' ' if line else ''}{line}" for line in self.doc(name)]
            out += [
                f'    {ty.removesuffix("Op")}({ty}) = "{op["opName"]}" @ {code} {{',
                f"        results: [{self.slots(op['results'], kinds=True)}],",
                f"        operands: [{self.slots(op['arguments'], attrs=False, kinds=True)}],",
                f"        params: [{self.slots(op['arguments'], attrs=True)}],",
                f"        regions: [{self.slots(op['regions'])}],",
                f"        successors: [{self.slots(op['successors'])}],",
                f"        segmented: {'true' if 'AttrSizedOperandSegments' in traits else 'false'},",
                f"        same_type: [{self.same_type(op)}],",
                "    },",
            ]
        out.append("}")
        reserved = ", ".join(f'({c}, "{m}")' for c, m in reserved)
        out += [
            "",
            "impl Opcode {",
            "    /// 保留的编号：删掉的 op（编号、原助记符）。按编号把 [`Opcode::ALL`] 与它合起来就是删之前的整张表（指纹照旧）。",
            f"    pub const RESERVED: &[(u16, &str)] = &[{reserved}];",
            "}",
            "",
            "#[cfg(feature = \"asm\")]",
            "pub(crate) use names::{ENUMS, NUMERIC_ENV, SCALAR_ELEMS};",
            "",
            "/// 读入（feature `asm`）按 td 查名字的两张表：方言的枚举（td/Enums.td）、numeric_env 的字段（td/Attrs.td 的 NumericEnv）。",
            "#[cfg(feature = \"asm\")]",
            "mod names {",
            "use super::super::{EnumInfo, Field, FieldValue};",
            "",
            *self.enums(),
            "",
            "/// `#calvx.numeric_env` 的字段（td/Attrs.td 的 NumericEnv 的参数，按 td 的次序）。",
            "pub(crate) const NUMERIC_ENV: &[Field] = &[",
            *self.fields(NUMERIC_ENV),
            "];",
            "",
            "/// 标量寄存器收的元素（td/Base.td 的 CalVX_Scalar 展开，ODS 的类型定义名）。",
            f"pub(crate) const SCALAR_ELEMS: &[&str] = &[{self.quoted(self.elems(SCALAR))}];",
            "}",
        ]
        return "\n".join(out) + "\n"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 1
    Path(sys.argv[1]).write_text(Records(json.load(sys.stdin)).emit(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
