#!/bin/sh
# 推送前扫描。硬项命中 = 退出非零，禁止 push。
# 范围：当前已跟踪文件 + 全部历史提交（首次 push 会把整个历史推上去；rebase/force 改写也在此兜住）。
# 用法：make push-scan（或直接跑本脚本）；CI 也跑。
# 注：扫描范围排除本脚本自身——正文含检测模式的字面量，会自匹配。
set -e
fail=0

# 检测模式统一定义，索引与历史两套扫描共用，防止两处口径漂移。
# 口令类键只拦写死的值：引号里 8 位以上，或不带引号、16 位以上到行尾；变量名、类型标注、从别处读来的值、短占位串不拦。
PAT_SECRETS="BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20}|glpat-|xoxb-|sk-[A-Za-z0-9]{20}|(password|passwd|secret|api_key|apikey)[\"']?[[:space:]]*[:=][[:space:]]*b?[\"'][^\"'[:space:]]{8,}[\"']|(password|passwd|secret|api_key|apikey)[\"']?[[:space:]]*[:=][[:space:]]*[A-Za-z0-9+/_-]{16,}[[:space:]]*$"
PAT_URLCRED="://[A-Za-z0-9_.-]+:[^@/ ]+@"
# URL 口令位置整个是环境变量引用 ${NAME}（如 CI 用组织密钥 ${QA_READ_TOKEN} 拼取依赖的地址）不是写死的口令：
# 判之前先把这种占位抹成中性记号，再按 PAT_URLCRED 查——同一行里另有写死的口令照样命中。
neutralize_urlvar() { sed -E 's#://[A-Za-z0-9_.-]+:\$\{[A-Za-z_][A-Za-z0-9_]*\}@#://<变量>@#g'; }
PAT_CREDFILE="^凭证/|_ACCESS\.md|CONNECTIONS"
SELF=':!tools/scan_before_push.sh'
# 入库文字不许指向本机资料仓的规格：「规格 0xxx」「规格 §」「规格 4.9.3」与任何节号符 § 都算（写约束本身，不留指针）。
# 不算的两类先抹掉再查：与上游共用的交接合同文档（「合同第 4.7 节」「合同 §4.5.6」），
# 上游规格自己的引用（「SPEC-1.0 §9」）。同一行里另有别的指针照样命中。
PAT_SPECREF="规格 ?(0[0-9]{3}|§|[0-9]+\.[0-9])|§"
PAT_SPECREF_OK="合同 ?(第 ?)?§? ?[0-9][0-9.]*( ?节)?|SPEC-[0-9.]+ ?§ ?[0-9][0-9.]*"
# 入库文字也不许指向本机资料仓的规程：这个仓里「规程」只当本机文档的名字用，「上板规程第 3.3 节」「规程 6.3」
# 「规程附录 C」「规程的 c 组」「规程的例子」都是指针，写机制本身（判定行怎么写、哪一类判 BLOCKED、跨 4 KB 的行距组
# 怎么算）。不算的只有跨词碰出来的「规程」：「常规程序」「正规程度」「正规程式」一类先抹掉再查，同一行里另有指针照样命中。
# 本机规格的决策编号：决策记录那一节（§8.3）和它的条目号，不论前面是什么词都拦——「合同 §8.3 第 60 条」也拦，
# 上游的交接合同里没有 §8.3 这一节，也不按「条」编号。判的是原文，不先抹「合同 §x」。拦的写法：§8.3 本身；节号后面
# 紧跟条目号（「§4.7 第 3 条」「P8.3 #43」「合同 8.3 第 60 条」「第 4.7 节第 3 条」）；「合同」「规格」「决策（记录）」
# 后面紧跟「第 N 条」；「决策 #N」「第 N 条决策」。单独数第几条的是计数，不拦（「第 2 条语句」「记录的第 2 条」、报错里
# 第几条发射、文件自己列的第几条）；版本号后面的条号（「Apache-2.0 第 4 条」）也不算节号。
# 多字节的可选部分都套括号：C 区域设置下 ? 只管前一个字节。
PAT_DECISION="§ ?8\.3([^0-9]|\$)|§ ?[0-9][0-9.]* ?(节)? ?(的)? ?(第 ?[0-9]+ ?条|#[0-9]+)|[0-9]\.[0-9][0-9.]* ?#[0-9]+|(^|[^-.0-9A-Za-z])[0-9]+\.[0-9][0-9.]* ?(节)? ?(的)? ?第 ?[0-9]+ ?条|(合同|规格|决策) ?(记录)? ?(的)? ?第 ?[0-9]+ ?条|决策 ?(记录)? ?#[0-9]+|第 ?[0-9]+ ?条 ?决策"
# 单独的两位数条号（「第 12 条」）只列出来让人看：本仓的计数都在个位，两位数多半是决策编号。
PAT_DECISION_SOFT="第 ?[0-9][0-9]+ ?条"
PAT_RULESDOC="规程"
PAT_RULESDOC_OK="规程序|规程度|规程式"

echo "── 硬项（当前跟踪文件，命中即拦）──"
if git ls-files -z -- . "$SELF" | xargs -0 grep -lE "$PAT_SECRETS" 2>/dev/null | grep .; then
  echo "✗ 疑似密钥/口令"; fail=1; fi
if git ls-files -z -- . "$SELF" | xargs -0 grep -nE "$PAT_URLCRED" 2>/dev/null | neutralize_urlvar | grep -E "$PAT_URLCRED"; then
  echo "✗ URL 内嵌口令"; fail=1; fi
if git ls-files -- . "$SELF" | grep -E "\.DS_Store|__pycache__|\.pyc$|\.pytest_cache|\.ruff_cache|^\.venv/|\.claude/settings"; then
  echo "✗ 垃圾/本地配置入库"; fail=1; fi
if git ls-files | grep -iE "$PAT_CREDFILE"; then
  echo "✗ 凭证类文件入库（本地资料区外泄）"; fail=1; fi
if git ls-files -z -- . "$SELF" | xargs -0 ls -l 2>/dev/null | awk '$5 > 2000000 {print $5, $9; found=1} END {exit !found}'; then
  echo "✗ 超 2MB 大文件（该走 LFS 或不入仓）"; fail=1; fi
if git ls-files -z -- . "$SELF" | xargs -0 grep -InE "$PAT_SPECREF" 2>/dev/null | sed -E "s#$PAT_SPECREF_OK##g" | grep -E "$PAT_SPECREF"; then
  echo "✗ 入库文字指向本机规格（改写成自包含的说法：写约束是什么、为什么）"; fail=1; fi
if git ls-files -z -- . "$SELF" | xargs -0 grep -InE "$PAT_DECISION" 2>/dev/null; then
  echo "✗ 入库文字带本机规格的决策编号（前面是「合同」也拦；改写成决策本身：约束是什么、为什么）"; fail=1; fi
if git ls-files -z -- . "$SELF" | xargs -0 grep -InE "$PAT_RULESDOC" 2>/dev/null | sed -E "s#$PAT_RULESDOC_OK##g" | grep -E "$PAT_RULESDOC"; then
  echo "✗ 入库文字指向本机的规程（改写成自包含的说法：写机制本身）"; fail=1; fi

echo "── 硬项（全历史：曾提交后删掉的东西 push 时照样泄）──"
REVS=$(git rev-list --all)
if [ -n "$REVS" ]; then
  if git grep -lE "$PAT_SECRETS" $REVS -- . "$SELF" 2>/dev/null | grep .; then
    echo "✗ 历史提交中疑似密钥/口令（须 rebase 清除该提交后再推）"; fail=1; fi
  if git grep -nE "$PAT_URLCRED" $REVS -- . "$SELF" 2>/dev/null | neutralize_urlvar | grep -E "$PAT_URLCRED"; then
    echo "✗ 历史提交中 URL 内嵌口令（须 rebase 清除该提交后再推）"; fail=1; fi
  if git log --all --pretty=format: --name-only | sort -u | grep -iE "$PAT_CREDFILE" | grep .; then
    echo "✗ 历史提交中出现过凭证类文件名（须 rebase 清除该提交后再推）"; fail=1; fi
fi

echo "── 软项（仅提示，人来判断）──"
echo "· URL 带用户名（无口令）："; git ls-files -z -- . "$SELF" | xargs -0 grep -lE "://[A-Za-z0-9_.-]+@" 2>/dev/null | sed 's/^/    /' || true
echo "· 本机/他机绝对路径（本地资料区的路径不应出现在此）："
git ls-files -z -- . "$SELF" | xargs -0 grep -lE "/Users/|/private/tmp|/home/" 2>/dev/null | sed 's/^/    /' || true
echo "· 单独的两位数的条号（可能是本机规格的决策编号）："
git ls-files -z -- . "$SELF" | xargs -0 grep -IlE "$PAT_DECISION_SOFT" 2>/dev/null | sed 's/^/    /' || true
[ "$fail" -eq 0 ] && echo "✓ 硬项全过，可以 push（唯一合法远端见 CONTRIBUTING.md「推送边界」）" || { echo "✗ 有硬项，先处理再 push"; exit 1; }
