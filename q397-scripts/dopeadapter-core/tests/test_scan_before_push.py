"""推送前扫描（tools/scan_before_push.sh）的硬项：URL 内嵌口令、入库文字指向本机的规格与上板窗口规矩。

写死的口令照拦；口令位置整个是环境变量引用 ${NAME} 的不算口令。
入库文字里的规格编号、节号符照拦；对交接合同与上游规格自己的引用放行。
指向本机那几份规矩与计划的写法（名字、节号、附录、分组、例子）照拦；直接写机制本身、跨词碰巧连在一起的不算。
本机规格的决策编号（决策记录那一节、节号后面跟着的条目号）不论前面是什么词都拦，「合同」也一样；单独数第几条的不算。
"""

import pathlib
import shutil
import subprocess

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "tools" / "scan_before_push.sh"


def _repo(tmp_path: pathlib.Path, files: dict[str, str]) -> pathlib.Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    run = lambda *a: subprocess.run(a, cwd=repo, check=True, capture_output=True)  # noqa: E731
    run("git", "init", "-q")
    run("git", "config", "user.email", "t@example.invalid")
    run("git", "config", "user.name", "t")
    for name, text in files.items():
        (repo / name).write_text(text, encoding="utf-8")
    run("git", "add", "-A")
    run("git", "commit", "-q", "-m", "c")
    return repo


def _scan(repo: pathlib.Path) -> subprocess.CompletedProcess:
    return subprocess.run(["sh", str(SCRIPT)], cwd=repo, capture_output=True, text=True)


# 样例口令运行时拼出来：源码里不出现「用户:口令@」的字面量，免得推送前扫描扫到本文件自己。
CRED = "bot" + ":" + "s3cret" + "@"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="要 git")


def test_a_literal_password_in_a_url_is_a_hard_hit(tmp_path):
    repo = _repo(tmp_path, {"a.txt": f"url = http://{CRED}example.invalid/x\n"})
    out = _scan(repo)
    assert out.returncode != 0
    assert "URL 内嵌口令" in out.stdout


def test_an_environment_variable_reference_in_the_password_slot_is_not_a_hit(tmp_path):
    text = 'git config url."http://oauth2:${QA_READ_TOKEN}@example.invalid/".insteadOf "ssh://git@example.invalid/"\n'
    repo = _repo(tmp_path, {"ci.yml": text})
    out = _scan(repo)
    assert out.returncode == 0, out.stdout
    assert "URL 内嵌口令" not in out.stdout


def test_a_literal_password_next_to_a_variable_reference_on_the_same_line_is_still_a_hit(tmp_path):
    text = "a http://oauth2:${TOKEN}@example.invalid/ b http://" + CRED + "example.invalid/\n"
    repo = _repo(tmp_path, {"mixed.txt": text})
    out = _scan(repo)
    assert out.returncode != 0
    assert "URL 内嵌口令" in out.stdout


def test_a_literal_password_only_in_history_is_still_a_hard_hit(tmp_path):
    repo = _repo(tmp_path, {"a.txt": f"http://{CRED}example.invalid/\n"})
    (repo / "a.txt").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-q", "-am", "clean"], cwd=repo, check=True, capture_output=True)
    out = _scan(repo)
    assert out.returncode != 0
    assert "历史提交中 URL 内嵌口令" in out.stdout


def test_a_variable_reference_only_in_history_is_not_a_hit(tmp_path):
    repo = _repo(tmp_path, {"a.txt": "http://oauth2:${QA_READ_TOKEN}@example.invalid/\n"})
    (repo / "a.txt").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-q", "-am", "clean"], cwd=repo, check=True, capture_output=True)
    out = _scan(repo)
    assert out.returncode == 0, out.stdout


# 样例里的「规格编号」「节号符」也运行时拼出来：本文件自己是入库文字，字面量会被同一条硬项扫到。
SPEC = "规" + "格"
SECT = chr(0xA7)
SPEC_HIT = "入库文字指向本机规格"
# 决策编号的样例也拼着写：节号与条目号挨在一起、或「条」字紧跟在号后面的字面量，会被决策编号那条硬项扫到。
DEC = "8" + ".3"
TIAO = "条"
DECIDE = "决" + "策"
DECISION_HIT = "入库文字带本机规格的决策编号"


@pytest.mark.parametrize(
    "line",
    [
        f"# 见{SPEC} 0014 里的约定\n",
        f"# 见{SPEC}0015\n",
        f"# 见{SPEC} {SECT}4.5.2\n",
        f"# 见{SPEC} 4.9.3 的第二个示例\n",
        f"# 守卫按{SECT}4.1.2 第 3 步核对\n",
        f"# 见{SECT}{DEC} #46\n",
        f"# 合同第 4.7 节 与{SPEC} 0014 都管它\n",
        f"# SPEC-1.0 {SECT}9 和{SPEC} 0014\n",
    ],
)
def test_a_pointer_to_the_local_spec_is_a_hard_hit(tmp_path, line):
    out = _scan(_repo(tmp_path, {"a.py": line}))
    assert out.returncode != 0
    assert SPEC_HIT in out.stdout


@pytest.mark.parametrize(
    "line",
    [
        "# 合同第 4.7 节：一个作业一个 program\n",
        f"# 合同 {SECT}4.5.6 的写法\n",
        f"# 合同第 {SECT}4.5 节\n",
        f"# 对齐上游的 SPEC-1.0 {SECT}9\n",
        f"# 对齐上游的 SPEC-2.1 {SECT} 9.3\n",
        f"# 非{SPEC}数与最小{SPEC}指数是浮点术语\n",
        "# 第 3 步先核哈希\n",
    ],
)
def test_contract_and_upstream_references_and_plain_words_are_not_hits(tmp_path, line):
    out = _scan(_repo(tmp_path, {"a.py": line}))
    assert out.returncode == 0, out.stdout
    assert SPEC_HIT not in out.stdout


def test_a_pointer_only_in_history_is_not_a_hit_because_history_cannot_be_rewritten(tmp_path):
    repo = _repo(tmp_path, {"a.py": f"# 见{SPEC} 0014\n"})
    (repo / "a.py").write_text("# 自包含的说法\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-q", "-am", "clean"], cwd=repo, check=True, capture_output=True)
    out = _scan(repo)
    assert out.returncode == 0, out.stdout


@pytest.mark.parametrize(
    "line",
    [
        # 前面是「合同」也拦：上游的交接合同里没有这一节，也不按条编号
        f"// 为什么能擦（合同 {SECT}{DEC} 第 60 {TIAO}）\n",
        f"# 见合同 {SECT}{DEC} 的约定\n",
        f"# 对齐上游的 SPEC-1.0 {SECT}{DEC}\n",
        f"# 守卫照合同 {SECT}4.7 第 3 {TIAO}\n",
        f"# 运行期守卫（P{DEC} #43）\n",
        f"# 合同 {DEC} 第 60 {TIAO}\n",
        f"# 合同第 4.7 节第 3 {TIAO}\n",
        f"# 合同第 60 {TIAO}\n",
        f"# {DECIDE}记录的第 12 {TIAO}\n",
        f"# 见{DECIDE} #12\n",
        f"# 第 12 {TIAO}{DECIDE}\n",
    ],
)
def test_a_decision_number_of_the_local_spec_is_a_hard_hit_whatever_word_comes_before_it(tmp_path, line):
    out = _scan(_repo(tmp_path, {"a.py": line}))
    assert out.returncode != 0
    assert DECISION_HIT in out.stdout


@pytest.mark.parametrize(
    "line",
    [
        # 单独数第几条的是计数：报错里的第几条发射、第几条语句、自己文档里列的第几条
        "# 第 2 条语句的发射没留下\n",
        "# note 1 条、记录的第 2 条\n",
        "# 第 3 条提示词第 4 步\n",
        "# 模块文档「几处取舍」第 1 条\n",
        "# 改过的文件要写明（Apache-2.0 第 4 条 b 项）\n",
        "# 版本 0.3.1，第 2 条输出\n",
        "# 合同第 4.7 节：一个作业一个 program\n",
        f"# 合同 {SECT}4.5.6 的写法\n",
        f"# 合同 {SECT}8.30 的写法\n",
        "x = 1.5  # 注释\n",
    ],
)
def test_counting_items_and_contract_sections_are_not_decision_numbers(tmp_path, line):
    out = _scan(_repo(tmp_path, {"a.py": line}))
    assert out.returncode == 0, out.stdout
    assert DECISION_HIT not in out.stdout


def test_a_bare_two_digit_item_number_is_only_listed_for_a_person_to_judge(tmp_path):
    repo = _repo(tmp_path, {"a.py": f"# 照第 60 {TIAO}改\n", "b.py": "# 第 2 条语句\n"})
    out = _scan(repo)
    assert out.returncode == 0, out.stdout
    hint = out.stdout.split("两位数的条号")[1]
    assert "a.py" in hint and "b.py" not in hint


def test_a_decision_number_only_in_history_is_not_a_hit(tmp_path):
    repo = _repo(tmp_path, {"a.py": f"# 合同 {SECT}{DEC} 第 60 {TIAO}\n"})
    (repo / "a.py").write_text("# 自包含的说法\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-q", "-am", "clean"], cwd=repo, check=True, capture_output=True)
    out = _scan(repo)
    assert out.returncode == 0, out.stdout


# 指向本机规矩的那个词也运行时拼出来，理由同上；命中时的报错里也有它。
RULES = "规" + "程"
BOARD_RULES = "上板" + RULES
RULES_HIT = "入库文字指向本机的" + RULES


@pytest.mark.parametrize(
    "line",
    [
        f"# 停服与复服见{BOARD_RULES}第 3.3、4.5 节\n",
        f"# 照{BOARD_RULES} 6.3 的失败分类\n",
        f"# 线上服务停掉之后按{BOARD_RULES}开的窗口\n",
        f"# 三态的退出码（{RULES} 6.1）\n",
        f"# 显式放行要先报（{RULES}第 5 节 C1）\n",
        f"# 保现场（{RULES}4.1 第一行）\n",
        f"{RULES}附录 C：③ 的判卷另加 strides\n",
        f"# 否则这一组（{RULES}的 c 组）没有效\n",
        f"# {RULES}的例子：第 21 行从 4032 起\n",
        f"# 常{RULES}序之外另见{RULES}附录 C\n",
    ],
)
def test_a_pointer_to_a_local_rules_document_is_a_hard_hit(tmp_path, line):
    out = _scan(_repo(tmp_path, {"a.py": line}))
    assert out.returncode != 0
    assert RULES_HIT in out.stdout


@pytest.mark.parametrize(
    "line",
    [
        "# 要开真板须在上板窗口里设 DOPEADAPTER_BOARD_WINDOW=yes\n",
        "# 失败分类表：码 1 的类配 FAIL、码 2 的类配 BLOCKED\n",
        "# 设备级故障之后要不要 reprobe 由人决定，缺省保现场\n",
        "# 跨 4 KB 的行距组：行宽 128 B、行距 192 B 时第 21 行跨界\n",
        # 跨词碰巧连在一起的不是指针：常规＋程序、正规＋程度、正规＋程式
        f"# 按常{RULES}序走，不另开分支\n",
        f"# 对齐到正{RULES}度的一半\n",
        f"# 正{RULES}式的写法\n",
    ],
)
def test_writing_the_mechanism_itself_or_a_word_that_merely_contains_the_two_characters_is_not_a_hit(
    tmp_path, line
):
    out = _scan(_repo(tmp_path, {"a.py": line}))
    assert out.returncode == 0, out.stdout
    assert RULES_HIT not in out.stdout


def test_a_rules_pointer_only_in_history_is_not_a_hit(tmp_path):
    repo = _repo(tmp_path, {"a.py": f"# 见{BOARD_RULES} 6.3\n"})
    (repo / "a.py").write_text("# 自包含的说法\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-q", "-am", "clean"], cwd=repo, check=True, capture_output=True)
    out = _scan(repo)
    assert out.returncode == 0, out.stdout


# 写死的口令与密钥值照拦；认证代码里的变量名、类型标注、从别处读来的值不拦
# （11-09：门卫验签代码的 secret 变量名被当成了口令）。
# 样例的键名与值都运行时拼出来，免得推送前扫描扫到本文件自己。
_PW, _SEC, _KEY = "pass" + "word", "sec" + "ret", "api" + "_key"
_LIT = "x7Kq" + "9vLm" + "2Rt8"


@pytest.mark.parametrize(
    "line",
    [
        f'{_PW} = "{_LIT}"\n',
        f"{_KEY}: '{_LIT}'\n",
        f'"{_SEC}": "{_LIT}"\n',
        f'{_SEC} = b"{_LIT}"\n',
        f"{_KEY}: {_LIT}{_LIT}\n",
    ],
)
def test_a_secret_value_written_out_in_the_file_is_a_hard_hit(tmp_path, line):
    repo = _repo(tmp_path, {"a.txt": line})
    out = _scan(repo)
    assert out.returncode != 0
    assert "疑似密钥" in out.stdout


@pytest.mark.parametrize(
    "line",
    [
        f"def _mac({_SEC}: bytes, text: str) -> str:\n",
        f"        {_SEC} = bytes.fromhex(text)\n",
        f"        {_KEY}=None,\n",
        f"        self._{_SEC}: bytes | None = None\n",
        f'{_PW} = os.environ["PW"]\n',
        f'{_KEY} = "EMPTY"\n',
    ],
)
def test_names_annotations_short_placeholders_and_values_read_from_elsewhere_are_not_hits(tmp_path, line):
    repo = _repo(tmp_path, {"a.py": line})
    out = _scan(repo)
    assert "疑似密钥" not in out.stdout, out.stdout


def test_a_secret_value_only_in_history_is_still_a_hard_hit(tmp_path):
    repo = _repo(tmp_path, {"a.txt": f'{_PW} = "{_LIT}"\n'})
    (repo / "a.txt").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-q", "-am", "clean"], cwd=repo, check=True, capture_output=True)
    out = _scan(repo)
    assert out.returncode != 0
    assert "历史提交中疑似密钥" in out.stdout
