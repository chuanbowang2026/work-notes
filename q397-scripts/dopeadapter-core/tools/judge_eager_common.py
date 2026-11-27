"""逐算子关口判卷脚本共用的小件（只用标准库）：判定行、bf16 参照、证据读取、判卷框架、驱动证据判卷。

判卷脚本在 `python3 -I` 下跑（Mac、Linux 机、板机上一致）：`-I` 不把脚本所在目录放进 sys.path，脚本自己把
本目录加在 sys.path 的最后（只加这一个目录，不加当前目录；放最后，标准库先找）。判卷只读证据目录、不往里写，
不 import dopeadapter、torch、triton 与接入仓的任何包；跑作业的程序只收证据，PASS 不能靠它自己打印，事后在
别的机器上也能重判。

## 判定行与退出码（格式与窗口里驱动脚本打的判定行逐字一致）

最后一行永远是判定行，其后不再有输出：

    # 判定：PASS|FAIL|BLOCKED（<类> <补充>），退出码 <码>

退出码 0 PASS / 1 FAIL / 2 BLOCKED，拿不准一律 2。补充折成一行：按所有会让 `str.splitlines()` 断行的字符
切开（不只 `\\n`、`\\r`，`\\x0b`、`\\x0c`、U+0085、U+2028 也算），去掉每段两头的空白与空段，一个空格接回；超过
300 个字符截断并以 `…` 结尾；补充为空就连类后面的空格一起省掉。类名限下文「失败怎么归类」列的那批加 `ok`，
设备级故障写成一个词 `device_fault+needs_recovery`；每个类只配它在那张分类里的码（码 1 的类配 FAIL，码 2 的
类配 BLOCKED，`dry_run` 配 PASS 或 BLOCKED，`ok` 配 PASS），对不上的不写：判卷自己要写出对不上的判定行时，末行
改写成 BLOCKED `script_error`。`--help` 不是一次运行，没有判定行；用法错、没接住的异常都按 2 收场。

## 发射日志（设备层写，判卷只读；v2，kabi）

格式以设备层发射日志的模块文档（`crates/eager/src/journal.rs`）为准；判卷只读下面这些，每条规则的细则在
`kabi_journal.py` 的模块文档里。2026-10-31 起设备层只写单文件格式（一个会话一份追加写的 `journal.bin`，
`read_journal` 自动认出来读）；2026-10-31 之前写的逐目录格式（`launches/<序号>-<kernel 名>/` 下
`abi.txt`/`in.txt`/`out.txt` 三个文件）设备层自己不会再写，判卷仍读得懂，读旧证据用。两种格式包着的键值内容
（下面列的这些）完全一样，只是「怎么把它们装进文件」不同，下面按新格式的说法写（「开始记录」即旧格式的
`abi.txt`+`in.txt`，「结束记录」即旧格式的 `out.txt`）。

- 序号：从 1 起，不回绕、不回收；一次失败的「开始」自己的写（单文件格式下才有这回事）会白白用掉一个序号，
  读出来是良性的跳号，记一笔问题但不连累别的发射。
- 「开始」记录：`form`（恒为 `K`）、`grid`、两行 `csr`、`elf_hash`（两个 `0x` 加小写十六进制）、`kernel_id`、
  `expansion`（`single`｜`per_program`）、`jobs`、每个实参一行
  `arg <序号> <种类> <名字> <值>`（种类 `ptr`、`i32`、`u32`、`i64`、`f32`；`ptr` 的值是地址加求值后的
  extent，`f32` 写位型）、每个发射字一行 `launch <角色> <值>`、第一个作业的寄存器写表
  `kabi_write <块内偏移> <值>`（`R_ID` 在前）、`abi_file abi.txt <字节数>`。
- ABI 原文：ABI 记录 v2 原文：第一行 `dope_abi 2`，指针 `arg <序号> ptr <名字> <访问> <extent 表达式>`，
  整数 `arg <序号> <种类> <名字> [stride <元素字节数>…]`，发射字 `launch <角色>`。
- 结束记录：`result`（`ok`｜`job_fault`｜`device_fault`｜`rejected`）、`jobs_done`、`code`、`message`。
  `rejected` 是发射在 `begin` 之后被设备层拒收、没有提交作业（程序区放不下：先卸最久没用的，仍不行才拒；
  真后端的载入过程可能已经写过程序区，所以不说设备没被碰过），一定带 `code`（稳定的字符串码，如
  `program_area_exhausted`）与 `message`，没有 `device_ns`。设备层的计数器 `launches` 只数成功的发射，
  所以被拒收的发射不进计数。
- 读的一方按 `\\n` 切行，不用 `splitlines()`：`message` 里只转义了 `\\r` 与 `\\n`，别的断行符会被它误当成
  行尾。别的行不认识就略过。
- 单文件格式自身的框架问题（尾部撕裂、校验不对、认不出的记录种类、结束记录配不上开始记录）判
  `evidence_incomplete`：日志本身写坏了或被改过，不是守卫漏了。

日志文件按字节读（严格 UTF-8），不靠通用换行转换：`in.txt`、`out.txt` 与 meta.txt 里有 `\\r`（设备层与驱动都
不写 CRLF）就报证据不全；`abi.txt` 的大小按文件的原始字节数，ABI 文本的 CRLF 照收。

结构先于取值。结构：

- 每个单值键恰好一行（`in.txt`：form、grid、elf_hash、kernel_id、expansion、jobs、abi_file；
  `abi.txt`：form、kernel、kernel_id、expansion、elf_hash，第一条有效行是 `dope_abi`
  且只有一行；`out.txt`：每个键恰好一行）；csr 恰两行；grid 三个数；旧日志里的 `captable`（`in.txt`、
  `abi.txt`）与 `constructs`（`abi.txt`）行（现在不再写）照收、忽略；
- `in.txt` 与 `abi.txt` 两处的 form、kernel_id、expansion、elf_hash 一致；`abi_file` 记的字节数等于
  `abi.txt` 的实际大小；实参行写全、两处个数相同；发射字的角色两处一样；写表至少有 `R_ID` 一行。

结构不合是日志写坏了或被改过，判 BLOCKED `evidence_incomplete`，不是守卫漏了。结构全了，取值违反守卫规则才判
FAIL `contract_violation`：记录版本不认识、grid 不合法、CSR 取 0、64 位标量超出 v1 的范围、行距不合规、指针
没对齐或不在 kabi 的范围里、有写的一对区间相交、extent 与记录里的表达式代入本次实参求出来的不同、写表与本次
实参编出来的不同、作业数与 expansion 和 grid 对不上。

同一个 `result` 写了两遍，哪个才对说不清：取更严的那个（设备级故障、作业级故障、被拒收、ok），并报证据不全。

## 失败怎么归类（只用下面列出的类）

- 后端名不是 `dort`（假后端的证据加 `--allow-fake` 才收，见下）：FAIL `backend_mismatch`。
- open 之后 `status()` 不是 Success：BLOCKED `hardware_lifecycle_failure`。
- DeviceRT 版本字不在已知集（含读不到），又没给 `--allow-unknown-drt`：BLOCKED `env_blocked`。
- 输出与主机 bf16 的参照不逐位相同：FAIL `numeric_mismatch`。
- 发射记录违反守卫的规则，即本该被守卫拒的发射没被拒（见上，取值规则逐条在 `kabi_journal.py`；另加：这一关
  不许放行 pending 而设备级的开关或发射日志里写的 `allow_pending` 是放行了的）：FAIL
  `contract_violation`。CSR 的两个字里任何一个
  取 0 都判（作业记录里取值 0 的 CSR 算合同违反）；设备层的守卫只拒 `past_kv_cur_seq_len` 为 0，所以守卫放行的
  `cur_seq_len` 为 0 的发射，判卷也判 FAIL。
- 发射日志里有作业级／设备级故障，或驱动记着这条语句出了故障（日志里没有这次发射、没写完、或与驱动记的
  不是同一级，照驱动记的，不同级取更严的）：FAIL `job_fault`／`device_fault+needs_recovery`。
- 一条语句的发射计数增量不是关口要的（0 是没经设备 kernel，多于期望是多发了），或 expansion 不是关口
  要的、成功的发射 `jobs_done` 不等于 `jobs`：FAIL `behavior_mismatch`。
- 驱动记着这条语句被设备层同步拒绝：守卫拒绝（设备没被碰过，日志里没有这次发射）、或 `begin` 之后被拒收
  （日志里是 `result rejected`，补充里写 `code` 与 `message`，没有提交作业，计数不涨）：BLOCKED `other`。
- 驱动记着这条语句在发射之前被它自己拒了（`refused:elf_hash_mismatch`，驱动自己的码，不是设备层的拒绝：装配
  出镜像之后、发射之前，两核 ELF 的哈希与窗前记下的不同，驱动不拿没演练过的 ELF 上板）：BLOCKED
  `precondition`。这条语句没有发射：计数不涨，日志里没有这次发射；输入已经上传过设备，所以不说设备没被碰过。
  补充写那一条与窗前记下的那一对哈希（`case.<k>.recorded_elf_hash`，驱动照写），驱动记着装出来的那一对
  （`case.<k>.assembled_elf_hash`，发射前核对时记下的）就一起写出来；没有这个键的证据（老驱动），装出来的
  那一对不在证据里，在驱动的标准输出（`elf_hash <case> …`）与它的末行里，补充说明去那里看。没有
  `recorded_elf_hash`、计数涨了、日志里却有这次发射，是证据对不上：BLOCKED `evidence_incomplete`，压过它。
- 驱动记着这条语句在发射之前被它自己拒了、码是 `address_not_target` 或 `compiled_in_window`（驱动自己的另两个
  码，归类同 `elf_hash_mismatch`）：BLOCKED `precondition`。`address_not_target` 只在地址阶梯里有：池放出来的
  缓冲起址不是计划里的目标地址，驱动不在不是目标的地址上发射，哪一块差多少在驱动的标准输出与 `ladder.txt` 里；
  `compiled_in_window` 是 triton-dope 的窗口驱动（⑤⑥）发现 launcher 在窗内现编了 kernel（预热的缓存没命中），
  窗内不许现编。同样没有发射：计数不涨，日志里没有这次发射。计数涨了，是证据对不上：BLOCKED
  `evidence_incomplete`，压过它。
- 跑成功的语句（`ok`）记着 `case.<k>.hash_checks` 而且不是 1（驱动在发射之前核哈希，核对只核第一次发射、
  用过即清：一条 kernel 语句只发射一次，该恰好看到一次；0 次是发射没经过核对或没发射，多于 1 次是第二次起
  没核、也不会被拒）：FAIL `behavior_mismatch`，与发射计数不对同在 `launches` 项，写在它之后。没写这个键的
  证据（老驱动、N1、往返）不判；被拒与没跑的语句不看它。
- 记着这条语句的拒绝码是 `evidence_incomplete`（这次发射的日志没写全：设备被碰过但没坏，日志里这次发射没有
  写完。有两种出处：发射做了而收尾写不了，计数涨了；后端报程序区满的拒绝而收尾又写不了，那一支不数发射，计数
  不涨）：BLOCKED `evidence_incomplete`，不是设备故障；没有证据就没有判。判卷不预设是哪一种。
- 对照关（g1a-1）的 `elf_hash` 与窗前记下的不同，而这次的地址与窗前记下的相同：FAIL `behavior_mismatch`
  （同样的输入编出了不同的产物；比不了的只记一笔，见下）。
- 证据缺、没写全、前后对不上，n1 与 G2 的 `elf_hash` 与窗前记下的不同，两份参照对不上，必过项被跳过：BLOCKED
  `evidence_incomplete`。
- `skipped` 的次序不对（前面没有拒绝或故障，或后面又有跑过的语句）：BLOCKED `evidence_incomplete`，记在
  `launches` 项里，别的项里有确认的不通过照样判 FAIL。
- 输入不在关口约定的取值里（不下结论）、用法错、必过清单没把关口的每一项列全：BLOCKED `precondition`。
- 解释器低于 3.10：BLOCKED `env_blocked`；脚本自己出了没想到的异常：BLOCKED `script_error`。

几处问题并存：必过项里有 FAIL 就判 FAIL（确认的不通过比没判的更要紧），否则判 BLOCKED，同一档按检查项
的次序取第一个；故障里设备级排在作业级前面（同一份证据里两级并存时取更严的，不取先出现的：设备级故障要保现场，
作业级的不碰板）；每条问题都逐条列在判定行之前的报告里。

## 必过清单、skip、演练

- 检查项：`backend`、`evidence`、`launches`、`elf_hash`、`inputs`、`outputs`（各关口自己的清单见各脚本）。
- `--require 项名,项名,…` 必给、不许为空。证据是 `dort` 的，清单要把关口的每一项都列上，
  少一项就不判（BLOCKED `precondition`）；必过项里有被跳过的（证据里没有可比的东西）判 BLOCKED
  `evidence_incomplete`，跳过数照实写在判定行补充的末尾。阈值写死在脚本里，命令行没有覆盖的口子。
- 条件项（`Gate.conditional`，现在只有对照关 g1a-1 的 `elf_hash`）：不是必过项，不进 `--require`（列进去是用法
  错）。能判就判：确认的不通过（FAIL）与证据写坏了（BLOCKED）照常定论；没法判的（没有可比的东西）只在报告与
  判定行补充里记一笔，不计入必过项的跳过数，不判 BLOCKED。
- 假后端的证据（`backend = fake`）：不加 `--allow-fake` 判 FAIL `backend_mismatch`；加了，类写 `dry_run`，
  标签只有 PASS 与 BLOCKED（本来不过的写 BLOCKED，真正的类在补充里），不是窗口的 PASS；演练也要把必过清单
  列全（必过清单是窗口命令与关口之间的一致性，不是设备事实，`--allow-fake` 只放过「证据来自假后端」）。
- `--allow-unknown-drt`：放行不在已知集里（或读不到）的 DeviceRT 版本字；显式放行要先报负责人。已知集只有
  `drt_words.py` 里的一份（2.1、3.0、3.1 三个），与 `crates/backend-dort/src/rules/drt.rs` 的
  `KNOWN_DRT_WORDS` 同值，`tests/test_drt_words.py` 对着比；板上是哪个版本字就用哪个，读到的版本字（含解码）
  写进每关的报告。

## 驱动证据（关口 n1、roundtrip、add：开设备的驱动脚本写，判卷只读）

驱动一关一个进程，证据目录是新目录；开设备时把设备层的发射日志目录给成证据目录本身（目录里一开始不许有
`launches/` 与 `mem.txt`，设备层见了旧证据就拒绝打开）：

    <证据目录>/
        meta.txt                     驱动自己记的东西，见下
        launches/<序号 4 位>-<kernel 名>/{abi.txt, in.txt, out.txt}
                                     设备层的发射日志，没有 out.txt 即那次发射没有结束
        <case>.in0   <case>.in1      这条语句的两个输入的字节（小端；发射之前就落盘）；往返类只有 in0
        <case>.want                  torch CPU 对同一输入算出的结果的字节（加法类才有）
        <case>.out                   设备给出的结果，发射完成后读回的字节

`<case>` 是关口表里的 case 名（各脚本的模块文档列出）；bf16 一个元素 2 字节、小端。往返类（拷贝）不发
kernel：每个 case 只有源字节与读回的字节，发射计数的期望增量是 0，没有 elf_hash。往返类里的视图类 case
（表项的 `block` 非 0）另有四个文件：`in0` 是写进视图的那一段，`want` 是整块应有的字节，`out` 是整块读回来的
字节，`view` 是读视图自己读回来的字节；字节数核对按视图自己的字节范围（表项的 `nbytes`），细节在
judge_eager_g2.py。

`meta.txt`：`键 = 值`，一行一个，空行与 `#` 开头的行忽略，键不许重复：

    gate = n1                      关口名（n1、roundtrip、add），防判错目录
    backend = dort                 设备层开的后端：dort｜fake（dev.info() 的 backend）
    status = Success               open 之后 status() 的读数；只有布尔读数时，真写 Success、假写 NotSuccess
    drt_version = 0x03010101       DeviceRT 版本字（0x 加十六进制）；读不到或没有这个概念写 -
    allow_pending = yes            设备级的放行开关（yes｜no；驱动读设备层 `info()["allow_pending"]` 记，
                                   不写死），写进窗口记录；这条链上没有任何构造上过板，用到的构造在能力表里
                                   都是 pending，窗口里要 yes；torch-dope 那一关（没有放行 pending 的口）
                                   要 no，写 yes 判 contract_violation。每次发射放没放行是设备层在发射日志
                                   in.txt 里逐次写的 `allow_pending`（设备级的与这次发射自带的取「或」
                                   之后的结果），判卷读它
    launch_delta = 3               开设备之后到收尾，发射计数 launches 的总增量
    cores_per_job = 2              （可选）镜像包 manifest 的网格参数里一个作业管几个 program（正整数）。
                                   发射记录里带网格参数 `num_programs_x`（CalVX 1.0 的按作业发射）的加法
                                   语句要它：一条语句该发射 ⌈num_programs_x ÷ cores_per_job⌉ 次，
                                   `num_programs_x` 取自这条语句第一次发射的 in.txt 实参，各次发射要相同，
                                   作业号 `program_id_x` 依次是 0、1、2……；记录里没有网格参数的（旧
                                   launcher、桩链）仍是一条语句一次发射。有网格参数而这个键没写、写坏了，
                                   判 BLOCKED `evidence_incomplete`
    case.<k>.name = n1024          第 k 个 case 的名字（k 从 1 起，次序与关口表一致）
    case.<k>.outcome = ok          这条语句的结局：ok｜refused:<码>｜job_fault｜device_fault｜skipped（见下）
    case.<k>.launches_before = 100 这条语句之前发射计数 launches 的读数
    case.<k>.launches_after = 101  这条语句之后的读数
    case.<k>.recorded_elf_hash = 0x… 0x…
                                   窗前记下的这个 case 的两份 ELF 的哈希（FNV-1a 64 位）；没有就不写
    case.<k>.assembled_elf_hash = 0x… 0x…
                                   驱动在发射之前核哈希时看到的这条语句第一次发射装出来的两份 ELF 的哈希：
                                   发射了的、被驱动自己拒了的都有；没有核对（或没看到发射）就不写。写了就要是
                                   两个哈希，写坏了是证据不全；只在被驱动自己拒了的语句的补充里用，不另做比对
    case.<k>.hash_checks = 1       驱动在发射之前核哈希时，核对看到了这条语句的几次发射（含 0 次；被驱动自己
                                   拒了的那条是 1，被拒的那一次也算）；只有会登记核对的驱动（G2 的加法关）写，
                                   没写就不判。写了就要是非负整数，写坏了是证据不全

关口自己要的别的键写在各脚本的模块文档里（往返类成功语句前后的 `upload_bytes`、`download_bytes` 读数，add 的
`eager_current_is_same`）。

驱动怎么写 `meta.txt`（判卷靠它判，写法是前提，不是习惯）：

- 开成设备（`eager.open` 返回、取到 `status` 与版本字）之后立刻写头，先写头、再核闸：`gate`、`backend`、
  `status`、`drt_version` 与 `launch_delta = 0`。闸核不过（`status` 不是 Success、版本字不认识）时头已经
  写下了，驱动再停：判卷靠它判 `hardware_lifecycle_failure`、`env_blocked`；那时还没有 case 记录，缺的东西
  只另记一笔证据不全，不改闸的类。
- `eager.open` 自己抛异常（板被占、设备层 panic 之类）时没有设备可读，`status` 与版本字都写不出来：驱动不写
  meta.txt，末行照 window_kit 写原因与类（按它的映射，比如 `board_in_use` 判 BLOCKED `precondition`，
  `device_panicked` 判 FAIL `device_fault+needs_recovery`）。判卷读不到 meta.txt，判 BLOCKED
  `evidence_incomplete`（证据目录是空的、或里面只有一份存着驱动末行的文本，也一样）；这时以驱动末行的类为准，
  判卷的类只说证据不全。
- 每条语句之后整份重写一次（被拒绝、出了故障的也一样）：头、当前的 `launch_delta`、到这条语句为止的全部 case
  记录。这条语句的 `name`、`outcome`、`launches_before`、`launches_after`（往返类还有四个字节读数）与
  `<case>.in0`（加法类还有 `.in1`）一次写全。故障之后读计数用设备层的 `stats()`（设备级故障作废之后它仍读得
  出来），不用 `info()`（作废之后它报 `device_not_open`）。
- 整份原子替换：写临时文件、刷盘、改名盖掉 meta.txt；不追加、不原地改；只写 `\\n` 换行（不写 CRLF），
  键不重复。判卷认不了写了一半的文件，也分不出「写到一半却恰好合法的 `键 = 值`」的行（比如 `backend = dor`）。
- meta.txt 写坏了（重键、不是「键 = 值」的行、有 `\\r`）判 BLOCKED `evidence_incomplete`：里面的 case 记录
  整条不信，包括驱动自己记的结局（往返关里故障只凭驱动记的，所以那一关读不到它）；头部读得出来的 `status`
  与版本字照样判，发射日志照样读。驱动整份原子写，碰不到这一支，判卷不为它多做什么。
- 缺 `launch_delta`（头没写全）：总增量的对账不做，别的照判；驱动停在被拒绝的语句上时，缺它判 BLOCKED
  `evidence_incomplete`，不是 `other`（头部不全排在前面）。

语句的结局（`case.<k>.outcome`，每条语句一个，次序是关口表的次序）：

- `ok`：发射成功、结果读回来了；有 `<case>.want`（加法类）与 `<case>.out`，计数增量是关口要的。
- `refused:<码>`：设备层同步拒绝（驱动接住的 `Rejected`，码取它的 `code`）；只有 `elf_hash_mismatch`、
  `address_not_target`、`compiled_in_window` 例外，那是驱动自己在发射之前拒的（见失败怎么归类），不是设备层
  给的，日志里没有这次发射。守卫拒绝在 `begin`
  之前，设备没被碰过，日志里没有这次发射，计数不涨；`begin` 之后被拒收（没有提交作业），日志里有它一条同码的
  `result rejected`，计数不涨；码是 `evidence_incomplete` 的是这次发射的日志没写全：设备被碰过但没坏，日志里
  这次发射没有写完；发射做了而收尾写不了的计数涨了，后端报程序区满的拒绝而收尾又写不了的计数不涨（算一次
  拒绝，不算发射）。
- `job_fault`｜`device_fault`：这条语句出了作业级／设备级故障（驱动接住的 `EagerFault`，按它的 `level` 写）。
  加法类的日志里该有一条同样结局的发射，计数不涨（`launches` 只数成功的发射）；往返类不发 kernel，日志里没有
  发射记录，只凭驱动记的。
- `skipped`：没有跑。驱动在前面一条语句被拒绝或出了故障之后就停下，后面没跑的语句逐条记 `skipped`。

被拒绝或出了故障的语句只要 `<case>.in0`（加法类还有 `.in1`；输入先落盘，发射之前就在），`.want`、`.out` 写了
也不看。`skipped` 的语句只要 `case.<k>.name` 与 `case.<k>.outcome` 两个键，没有文件，计数键可以不写，写了就要
都是数、前后相等。什么也没记的语句（连 case 键都没有）不是 `skipped`，按证据不全判 BLOCKED
`evidence_incomplete`。

`skipped` 的次序：它前面要有一条记着 `refused:<码>`、`job_fault` 或 `device_fault` 的语句，它后面只许全是
`skipped`。前面没有拒绝或故障的 `skipped`、`skipped` 之后又有跑过的语句，都是证据对不上：BLOCKED
`evidence_incomplete`，记在 `launches` 项里，不挡别的项（别的项里有确认的不通过，照样判 FAIL）。数值不对不是
停下的理由：照常记 `ok`、往下跑，对错由判卷自己比。

驱动停下之后，没有别的问题时，关口的判定类取停下的那条语句的类：`job_fault` 判 FAIL `job_fault`，
`device_fault` 判 FAIL `device_fault+needs_recovery`，`refused:<码>` 判 BLOCKED `other`（码是
`evidence_incomplete` 的判 BLOCKED `evidence_incomplete`，码是 `elf_hash_mismatch`、
`address_not_target`、`compiled_in_window` 的判 BLOCKED `precondition`）；后面的 `skipped` 不算证据缺。
别处另有问题时仍照上面的次序：FAIL 压过 BLOCKED，同一档按检查项的次序取第一个。

怎么把发射日志对到语句上：语句按 case 的次序执行，每条语句的增量（after − before）就是它名下的发射条数
（`launches` 只数成功的发射），日志按序号依次分给它们；记着被拒（码不是 `evidence_incomplete`）的语句，若分完
它的发射之后日志里的下一条是同码的 `result rejected`，记着故障的语句，若下一条是故障的结局（没写完的也算：
收尾写不了就是这样），那一条也归它；记着 `evidence_incomplete` 而增量是 0 的语句（后端报程序区满的拒绝收尾
写不了，不数发射），若下一条没写完（没有 `out.txt`），那一条也归它；分完之后日志里不许有剩的（有剩的是没有
计数交代的发射），总增量要等于 `launch_delta`。`evidence_incomplete` 的语句，增量只会是关口要的（发射做了）
或 0（拒绝），别的数对不上。哈希按数比（`0x` 前缀、大小写、补不补零都不论）。

证据不全怎么判：驱动在第一个不过的地方停下，设备级故障之后更是不再发命令，所以失败的证据必然缺尾，缺尾不能
盖住已经确认的不通过。按读得通的部分逐项下结论，读不通的记在 `evidence` 项里：

- 头部的闸独立判：`status` 不是 Success、版本字不在已知集，都不以 `launch_delta` 与 case 在不在为前提（驱动在
  闸上停下时头里只有 `launch_delta = 0`、还没有 case 记录；头里没有 `launch_delta` 的也照判，缺的另记一笔）；
  meta.txt 写坏了（重键、不是「键 = 值」的行），头部的闸照样看读得出来的键。
- 发射日志里的故障、违反守卫规则的发射，不论 meta.txt 与 case 文件全不全都报，日志目录读得通就够；meta.txt
  读不到后端名也照看日志，头部读得出来的 `status` 与版本字也照判（确认的不通过在前，闸在后，都没有才是
  证据不全）。
- case 按前缀读：到第一个键或文件不全的 case 为止都算数，对这一段跑 launches、elf_hash、inputs、outputs；
  后面没有的记成 `evidence` 项的 BLOCKED `evidence_incomplete`，只在前缀里没有 FAIL 时才起决定作用（驱动停在
  拒绝或故障上、后面没记 skipped 的，缺的那段只记一笔，不再算证据缺）。
- 对账（日志里有没有语句认领不了的发射、各条语句的增量加起来对不对 launch_delta）要 case 记录齐了才做。

判什么（项名就是 `--require` 的项名）：

- `backend`   证据的后端名是 dort（假后端加 `--allow-fake`，见上）。
- `evidence`  meta.txt 与各 case 的文件齐全、写法对、长度对，关口名对得上；status 是 Success；版本字在
              已知集；日志读得通。证据不全的部分都记在这一项里（BLOCKED，类按上面的说法）。
- `launches`  每条语句的计数增量恰是关口要的；日志里每次发射都结束了、没有故障；每次发射的记录合守卫与
              kabi 编码的规则（取值规则逐条在 kabi_journal.py）；expansion 是这一关允许的、成功的发射
              `jobs_done` 等于 `jobs`；meta.txt 记的设备级 `allow_pending` 与发射日志里逐次写的都是这一关
              允许的（设备级是 yes 而哪次日志写 no，是日志或驱动记录被改过，判证据对不上）；被拒绝、出了故障的
              语句按它们的结局判（见上），`skipped` 的语句不核计数、只核次序；日志与计数前后一致。
- `elf_hash`  每次发射的 `elf_hash`（日志里）与窗前记下的逐个相同；有发射的 case 没记哈希，这一项跳过。
              有 kernel 的关口才有这一项（对照关里它是条件项，见 judge_eager_g1.py）。
- `inputs`    判分的加法 case 的输入是有限的非次正规 bf16（不是不下结论）；驱动存的 torch CPU 结果与
              判卷自己算的 bf16 参照（f32 相加、舍入到最近偶数）逐位相同（对不上，两份参照谁对说不清，
              不下结论）。往返 case 的源数据不能全是 0、也不能几乎没有变化。不判分的 case（特殊值）不查。
- `outputs`   设备读回的结果与参照逐位相同（往返按字节比）；`inputs` 有问题时参照不可信，不判。不判分
              的 case 只与 torch CPU 的结果逐元素比（NaN 只比是不是 NaN），写进报告、不挂对错。
- `device_layer`  驱动记的 `eager_current_is_same` 是 yes（torch-dope 与 launcher 共用同一个设备层）；
              no 判 `behavior_mismatch`，没记这一行记跳过。add 才有。

**参照只能用喂给板子的那份字节算。** 判卷的参照（加法类的 bf16 结果、往返类的源字节）
一律从证据里驱动在上传之前落盘的输入（`<case>.in0`、`<case>.in1`）算出来，不按种子、
计划或任何别的东西重新生成输入再算：同一个种子在 macOS 与 Linux 上（numpy、torch 的生成器、
不同版本的 Python）随机出来的位型可以不同，两边各自重新生成就会得到不同的参照，
同一份证据在两台机器上判出不同的结论。所以 `judge_eager_*.py` 不 import 任何随机数库
（`tests/test_judge_reference_rule.py` 扫它们的源码守着），输入的字节只有一份、就在证据里。
"""

from __future__ import annotations

import argparse
import operator
import re
import struct
import sys
import traceback
import zlib
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NoReturn

# 判卷脚本在 python3 -I 下跑：不把脚本所在目录放进 sys.path，这里自己加（只加本目录；放最后，标准库先找）。
sys.path.append(str(Path(__file__).resolve().parent))
import drt_words  # noqa: E402
import kabi_journal  # noqa: E402

BACKEND = "dort"
FAKE_BACKEND = "fake"
# 设备层的拒绝码：这次发射的日志没写全（发射做了而收尾写不了，或后端报程序区满的拒绝而收尾又写不了）；
# 设备被碰过但没坏，不是设备故障。
EVIDENCE_INCOMPLETE = "evidence_incomplete"
# 驱动自己的拒绝码（`refused:<码>` 里的码，不是设备层给的）：装配出镜像之后、发射之前，两核 ELF 的哈希与
# 窗前记下的不同，驱动不拿没演练过的 ELF 上板，这一条不发射。设备层从不写这个码：日志里不会有它的条目。
ELF_HASH_MISMATCH = "elf_hash_mismatch"
# 驱动自己的另两个拒绝码，归类同 elf_hash_mismatch：BLOCKED precondition。同样不是设备层给的：
# 日志里不会有它们的条目，计数不涨。
#   address_not_target：地址阶梯（步骤 ④）里，池放出来的缓冲起址与计划里的目标地址对不上，驱动不发射；
#   compiled_in_window：triton-dope 的窗口驱动（⑤⑥）发现 launcher 在窗内现编了 kernel（预热的缓存没命中），
#                       窗内不许现编，驱动不发射。
ADDRESS_NOT_TARGET = "address_not_target"
COMPILED_IN_WINDOW = "compiled_in_window"
#: 这两个码在判定行补充里说给人听的原因（码在前一句，原因在后）。
PRECONDITION_REFUSALS = {
    ADDRESS_NOT_TARGET: (
        "池放出来的缓冲起址不是计划里的目标地址，不在不是目标的地址上发射；"
        "哪一块差多少看驱动的标准输出与 ladder.txt"
    ),
    COMPILED_IN_WINDOW: (
        "launcher 在窗内现编了 kernel（预热的缓存没命中），窗内不许现编；缓存要在窗前的演练里热好，"
        "现编了几次看驱动的标准输出与它的末行"
    ),
}
DRIVER_REFUSALS = (ELF_HASH_MISMATCH, *PRECONDITION_REFUSALS)
# 驱动记的两种故障结局，与发射日志 out.txt 里 result 的写法同名；对应判定行里的类与说给人看的级别。
FAULT_CLASSES = {"job_fault": "job_fault", "device_fault": "device_fault+needs_recovery"}
FAULT_LEVELS = {"job_fault": "作业级", "device_fault": "设备级"}
TERMINAL_RESULTS = (*FAULT_CLASSES, "rejected")  # 发射日志里没成功的三种结局：计数不涨
NO_JOURNAL_LAUNCH = "日志里没有这次发射的记录"
NO_JOURNAL_COPY = "往返不发 kernel，日志里没有发射记录"
# 已知的 DeviceRT 版本字只有 drt_words.py 里的一份（与 crates/backend-dort/src/rules/drt.rs 的 KNOWN_DRT_WORDS
# 同值，tests/test_drt_words.py 对着比）；这里不另抄。
KNOWN_DRT_WORDS = drt_words.KNOWN_DRT_WORDS
NOTE_LIMIT = 300
#: 窗口里每个作业的等待上限 30 s（不压小）：设备自报的耗时（各作业之和）不会超过它乘作业数。
JOB_WAIT_CAP_NS = 30 * 10**9
MIN_PYTHON = (3, 10)
EXIT_CODES = {"PASS": 0, "FAIL": 1, "BLOCKED": 2}
LABELS = {code: label for label, code in EXIT_CODES.items()}
_PASS, _FAIL, _BLOCKED = frozenset({"PASS"}), frozenset({"FAIL"}), frozenset({"BLOCKED"})
#: 判定行里能写的类与每个类能配的判定：失败分类表的「类」与「码」两列（码 1 是 FAIL、2 是
#: BLOCKED，dry_run 写「PASS / BLOCKED」），设备级故障在判定行里写成一个词，
#: 另加 PASS 用的 `ok`。
#: 判定与类对不上（PASS 配 job_fault 之类）是写的人的错，不收：拿不准一律按 BLOCKED，绝不是 PASS。
VERDICTS_OF: dict[str, frozenset[str]] = {
    "ok": _PASS,
    "dry_run": _PASS | _BLOCKED,
    "numeric_mismatch": _FAIL,
    "job_fault": _FAIL,
    "device_fault+needs_recovery": _FAIL,
    "contract_violation": _FAIL,
    "artifact_rejected": _FAIL,
    "behavior_mismatch": _FAIL,
    "perf_over_budget": _FAIL,
    "backend_mismatch": _FAIL,
    "engine_dead": _FAIL,
    "env_blocked": _BLOCKED,
    "hardware_lifecycle_failure": _BLOCKED,
    "evidence_incomplete": _BLOCKED,
    "window_overrun": _BLOCKED,
    "script_error": _BLOCKED,
    "precondition": _BLOCKED,
    "other": _BLOCKED,
    "service_held": _BLOCKED,
    "service_not_restored": _BLOCKED,
}
CLASSES = frozenset(VERDICTS_OF)

#: 一个问题：（退出码 1 或 2，类，说明）。
Problem = tuple[int, str, str]


def fail(cls: str, why: str) -> Problem:
    """确认的不通过：FAIL，退出码 1。"""
    return (1, cls, why)


def block(cls: str, why: str) -> Problem:
    """没能判：BLOCKED，退出码 2。"""
    return (2, cls, why)


def broken(why: str) -> Problem:
    """证据缺、没写全、前后对不上：BLOCKED `evidence_incomplete`。"""
    return (2, "evidence_incomplete", why)


class ReferenceUnavailable(Exception):
    """判卷算参照要的东西在判卷环境里没有（如 f32 加要核心的硬件位精确模型）：判 BLOCKED env_blocked。"""


# ---- 判定行 ----


def fold(note: str) -> str:
    """补充折成一行；过长截断，以 `…` 结尾。

    按所有会让 `str.splitlines()` 断行的字符切开，去掉每段两头的空白与空段，一个空格接回。判卷脚本的输出是
    按行读的：一个断行字符（`\\x0b`、`\\x0c`、U+0085、U+2028 也算）夹在判定行里，末行就被读成两半。
    """
    flat = " ".join(part.strip() for part in note.splitlines() if part.strip())
    return flat if len(flat) <= NOTE_LIMIT else flat[:NOTE_LIMIT] + "…"


def verdict_line(verdict: str, cls: str, note: str = "") -> str:
    """末行的判定行（不带换行）；判定或类名不认识、判定与类对不上、补充不是字符串，都抛 ValueError。"""
    if verdict not in EXIT_CODES:
        raise ValueError(f"判定要是 PASS、FAIL、BLOCKED 之一，给的是 {verdict!r}")
    if cls == "device_fault":
        raise ValueError(
            "类 'device_fault' 要写成 'device_fault+needs_recovery'：判定行里设备级故障是这一个词"
        )
    if cls not in CLASSES:
        raise ValueError(f"不认识的类 {cls!r}（只能用失败分类表的类名加 ok：{' '.join(sorted(CLASSES))}）")
    if verdict not in VERDICTS_OF[cls]:
        allowed = " 或 ".join(sorted(VERDICTS_OF[cls]))
        raise ValueError(f"类 {cls!r} 只能配 {allowed}（失败分类表里它的码），不能配 {verdict}")
    if not isinstance(note, str):
        raise ValueError(f"补充要是字符串，给的是 {note!r}")
    flat = fold(note)
    return f"# 判定：{verdict}（{cls}{' ' + flat if flat else ''}），退出码 {EXIT_CODES[verdict]}"


# ---- bf16 ----

_TO_FLOAT = [struct.unpack("<f", struct.pack("<I", word << 16))[0] for word in range(65536)]
assert array("f").itemsize == 4  # 下面把 f32 当 4 字节的无符号整数读


def unpack_words(data: bytes) -> list[int]:
    """小端的 16 位字；长度是奇数就抛 ValueError。"""
    if len(data) % 2:
        raise ValueError(f"长度 {len(data)} 不是 2 的倍数")
    return list(struct.unpack(f"<{len(data) // 2}H", data))


def pack_words(words: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(words)}H", *words)


def value_class(word: int) -> str:
    """bf16 位型的种类：normal、zero、subnormal、inf、nan。"""
    exponent, mantissa = (word >> 7) & 0xFF, word & 0x7F
    if exponent == 0xFF:
        return "nan" if mantissa else "inf"
    if exponent == 0:
        return "subnormal" if mantissa else "zero"
    return "normal"


def bf16_add_words(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """主机上的 bf16 `a + b`：f32 相加（舍入到最近偶数）、再舍入到最近偶数得 bf16，期望值不从我方实现里推。

    两个 bf16 在 double 里相加是精确的（指数差超过 44 位时小的那个远小于 f32 半个 ulp，舍入结果一样），
    所以 double 相加再转 f32 就是 f32 相加。NaN 一律写成 0x7FC0（torch 的 CPU 实现也这样）。
    """
    sums = array("f", [_TO_FLOAT[x] + _TO_FLOAT[y] for x, y in zip(a, b, strict=True)])
    out = []
    for (bits,) in struct.iter_unpack("=I", sums.tobytes()):
        if bits & 0x7FFF_FFFF > 0x7F80_0000:
            out.append(0x7FC0)
        else:
            out.append(((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF)
    return out


def first_diff(label: str, got: bytes, want: bytes) -> str:
    """两段 bf16 字节第一处不同的说明。"""
    if len(got) != len(want):
        return f"{label} 长度不对：{len(got)} 字节，要 {len(want)}"
    pairs = list(zip(unpack_words(got), unpack_words(want), strict=True))
    index = next(i for i, (x, y) in enumerate(pairs) if x != y)
    count = sum(x != y for x, y in pairs)
    return (
        f"{label} 首个不同：下标 {index}，设备 0x{pairs[index][0]:04x}，期望 0x{pairs[index][1]:04x}"
        f"（共 {count}/{len(pairs)} 个元素不同）"
    )


def first_byte_diff(label: str, got: bytes, want: bytes) -> str:
    """两段字节第一处不同的说明（往返只比字节）。"""
    if len(got) != len(want):
        return f"{label} 长度不对：{len(got)} 字节，要 {len(want)}"
    step = 4096  # 先找出第一个不同的块，再在块里找字节：16 MiB 也不必逐字节过一遍
    start = next(s for s in range(0, len(got), step) if got[s : s + step] != want[s : s + step])
    index = next(i for i in range(start, start + step) if got[i] != want[i])
    count = sum(map(operator.ne, got, want))
    return (
        f"{label} 首个不同：字节 {index}，设备 0x{got[index]:02x}，期望 0x{want[index]:02x}"
        f"（共 {count}/{len(got)} 个字节不同）"
    )


def same_bf16(x: int, y: int) -> bool:
    """两个 bf16 位型相同；NaN 只比是不是 NaN，不比载荷与符号。"""
    return x == y or (value_class(x) == "nan" and value_class(y) == "nan")


def operand_problems(name: str, *operands: bytes) -> list[Problem]:
    """判分的 case 的输入要是有限的非次正规 bf16（0 可以）：不是，对错就不能比（设备可能刷零），不下结论。"""
    odd = sorted({value_class(word) for data in operands for word in unpack_words(data)} - {"normal", "zero"})
    if not odd:
        return []
    why = f"输入越界：case {name} 的操作数里有 {'、'.join(odd)}（关口约定有限、非次正规的 bf16）；不下结论"
    return [(2, "precondition", why)]


def reference_problem(name: str, a: bytes, b: bytes, want: bytes) -> Problem | None:
    """驱动存的 torch CPU 结果要与判卷自己算的参照逐位相同；对不上，两份参照谁对说不清。"""
    ref = pack_words(bf16_add_words(unpack_words(a), unpack_words(b)))
    if ref == want:
        return None
    why = first_diff(f"case {name} 的 torch CPU 结果与判卷自己算的参照", want, ref)
    return broken(f"{why}；两份参照对不上，不下结论")


# ---- 证据文件的读取 ----


def read_meta(path: Path) -> tuple[dict[str, str], list[str]]:
    """读 `键 = 值` 的文件；读不了、写法不对、键写了两遍都记进问题，不抛。"""
    try:
        text = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        return {}, [f"没有 {path.name}"]
    except (OSError, ValueError) as error:
        return {}, [f"读不了 {path.name}：{error}"]
    meta: dict[str, str] = {}
    problems: list[str] = []
    if "\r" in text:  # 通用换行会悄悄把 CRLF 变成 \n：按字节读，有 \r 就照实报
        problems.append(f"{path.name} 里有 \\r（CRLF）：驱动按 \\n 写这个文件，不是它写的就是被改过")
    for line_no, raw in enumerate(text.split("\n"), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, equals, value = (part.strip() for part in line.partition("="))
        if not equals or not key:
            problems.append(f"{path.name} 第 {line_no} 行不是「键 = 值」：{line!r}")
        elif key in meta:
            problems.append(f"{path.name} 第 {line_no} 行：键 {key} 写了两遍")
        else:
            meta[key] = value
    return meta, problems


def number(text: str) -> int:
    """`0x` 加十六进制，或十进制（可带负号，前导零照收）；别的写法抛 ValueError。"""
    text = text.strip()
    return int(text, 16) if text.lower().startswith("0x") else int(text, 10)


def hash_pair(text: str) -> tuple[int, int] | None:
    """两个 64 位哈希（空格隔开，带不带 0x、大小写、补不补零都收）；写法不对回 None。"""
    parts = text.split()
    if len(parts) != 2 or not all(re.fullmatch(r"(0[xX])?[0-9a-fA-F]{1,16}", part) for part in parts):
        return None
    return int(parts[0], 16), int(parts[1], 16)


def hash_text(pair: tuple[int, int] | None) -> str:
    return "无" if pair is None else f"0x{pair[0]:x} 0x{pair[1]:x}"


def _lines(text: str, lenient: bool) -> list[tuple[str, str]]:
    """文本里的 `键 值` 行，只按 `\\n` 切（行尾多出来的一个 `\\r` 去掉，它另有问题报）。

    lenient（abi.txt）忽略行首尾空白、空行与 `#` 行（ABI 文本的解析器就是这么读的，CRLF 也收），日志照原样。
    """
    pairs = []
    for raw in text.split("\n"):
        line = raw.strip() if lenient else raw.removesuffix("\r")
        if line and not (lenient and line.startswith("#")):
            key, _, rest = line.partition(" ")
            pairs.append((key, rest))
    return pairs


@dataclass
class Launch:
    """发射日志里的一次发射：in.txt、abi.txt 的 `键 值` 行，out.txt 的键值（没有 out.txt 则为 None）。"""

    seq: int
    entry: list[tuple[str, str]]
    abi: list[tuple[str, str]]
    abi_size: int  # abi.txt 的字节数（按文件里的原始字节数，不是解码、换行转换之后的）
    out: dict[str, str] | None = None

    def field(self, key: str, *, abi: bool = False) -> str:
        """第一条以 key 开头的行的值；没有回空串。"""
        return next((rest for name, rest in (self.abi if abi else self.entry) if name == key), "")

    @property
    def result(self) -> str | None:
        """out.txt 里的 result（ok｜job_fault｜device_fault｜rejected）；没有 out.txt 即没有结束，回 None。"""
        return None if self.out is None else self.out.get("result", "")

    @property
    def elf_hash(self) -> tuple[int, int] | None:
        return hash_pair(self.field("elf_hash"))

    @property
    def kernel_id(self) -> int | None:
        text = self.field("kernel_id")
        return int(text, 16) if re.fullmatch(r"0[xX][0-9a-fA-F]{1,8}", text) else None

    @property
    def expansion(self) -> str:
        return self.field("expansion")

    @property
    def jobs(self) -> int | None:
        text = self.field("jobs")
        return int(text) if re.fullmatch(r"[0-9]+", text) else None

    @property
    def allow_pending(self) -> str | None:
        """in.txt 里的 allow_pending（yes｜no）：这次发射放行 pending 构造的开关开着没有。

        设备级的开关与这次发射自带的取「或」之后的结果；缺了或写坏了回 None（结构核对会报）。
        """
        text = self.field("allow_pending")
        return text if text in ("yes", "no") else None


# 结局的轻重：同一个 result 写了两遍、哪个才对说不清时，拿不准按最严的算
SEVERITY = {"device_fault": 3, "job_fault": 2, "rejected": 1}


def _launch_from_decoded_bytes(
    seq: int, entry_bytes: bytes, abi_bytes: bytes, out_bytes: bytes | None, problems: list[str]
) -> Launch | None:
    """按已经切好的字节构造一次发射的 `Launch`。

    严格 UTF-8、CRLF 检查、`out` 按键去重取更严——新旧两种日志格式解析完各自的字节之后共用这一步（内容的校验
    规则两边完全一样，不同的只是怎么把字节从文件／记录里切出来）。
    """
    label = f"发射 {seq:04d}"
    try:
        entry_text, abi_text = entry_bytes.decode("utf-8"), abi_bytes.decode("utf-8")
        out_text = None if out_bytes is None else out_bytes.decode("utf-8")
    except ValueError as error:
        problems.append(f"{label}：输入、ABI 原文或结局解不出合法 UTF-8（{error.__class__.__name__}）")
        return None
    for name, text in (("输入", entry_text), ("结局", out_text)):  # ABI 原文不在其内：CRLF 照收
        if text is not None and "\r" in text:
            problems.append(
                f"{label}：{name}部分里有 \\r（CRLF）：设备层从不写 CRLF，这份日志不是它写的，或被改过"
            )
    launch = Launch(seq, _lines(entry_text, False), _lines(abi_text, True), len(abi_bytes))
    if out_text is not None:
        launch.out = {}
        twice: dict[str, None] = {}
        for key, rest in _lines(out_text, False):
            if key not in launch.out:
                launch.out[key] = rest
                continue
            twice[key] = None
            if key == "result" and SEVERITY.get(rest, 0) > SEVERITY.get(launch.out[key], 0):
                launch.out[key] = rest
        problems.extend(f"{label}：结局部分里 {key} 写了不止一行（每个键恰好一行）" for key in twice)
    return launch


def _read_launch(seq: int, entry: Path, problems: list[str]) -> Launch | None:
    """旧的逐目录格式：读一次发射的三个文件（按字节读）；读不了回 None，写坏了的地方记进 problems。"""
    label = f"发射 {seq:04d}"
    try:
        entry_bytes = (entry / "in.txt").read_bytes()
        abi_bytes = (entry / "abi.txt").read_bytes()
        out_path = entry / "out.txt"
        out_bytes = out_path.read_bytes() if out_path.exists() else None
    except OSError as error:
        problems.append(f"{label}：in.txt、abi.txt 或 out.txt 读不了（{error.__class__.__name__}）")
        return None
    return _launch_from_decoded_bytes(seq, entry_bytes, abi_bytes, out_bytes, problems)


def _read_journal_legacy(root: Path) -> tuple[list[Launch], list[str]]:
    """只读旧证据：2026-10-31 之前的逐目录格式 `launches/<序号>-<kernel 名>/`。

    设备层自己不会再写这种格式，这个函数只为了读得懂已经存在的旧日志，不随新格式一起改。按序号排好的发射，
    加读不通的问题；没有 out.txt 的 out 为 None。
    """
    base = root / "launches"
    if not base.is_dir():
        return [], ["没有 launches/ 目录：发射日志没开，或这不是驱动留下的证据"]
    problems: list[str] = []
    found: list[tuple[int, Path]] = []
    for entry in base.iterdir():
        match = re.fullmatch(r"([0-9]{4,})-.+", entry.name)
        if entry.is_dir() and match:
            found.append((int(match[1]), entry))
        else:
            problems.append(f"launches/ 里有认不出的项 {entry.name}")
    launches: list[Launch] = []
    for expected, (seq, entry) in enumerate(sorted(found), 1):
        if seq != expected:
            problems.append(
                f"发射 {seq:04d}：序号不连续，第 {expected} 个目录该是 {expected:04d}（序号从 1 起，不回绕）"
            )
        if launch := _read_launch(seq, entry, problems):
            launches.append(launch)
    return launches, problems


JOURNAL_FILE_NAME = "journal.bin"  # 与 dopeadapter_eager::journal::JOURNAL_FILE_NAME 同一个名字
_FILE_MAGIC = b"DAJF"
_FRAME_HEADER = struct.Struct("<BQI")  # 种类（u8）、序号（u64）、负载长度（u32），都小端，13 字节
# 单次发射的开始、结束，加图重放聚合事件的开始、结束（`crates/eager/src/journal.rs` 模块文档）：
# 重放帧走自己独立的一路序号，这个函数只读单次发射，遇到重放帧原样跳过，不核对、不计入
# `expected_seq`。逐作业批量发射的「批开始」「批结束」（种类 5、6）：一批 n 个作业用掉单次发射的
# 连续 n 个序号，每个作业的输入与结局文本同单次发射，读的时候展开成 n 次发射。
_KIND_BEGIN, _KIND_END = 1, 2
_KIND_REPLAY_BEGIN, _KIND_REPLAY_END = 3, 4
_KIND_JOBS_BEGIN, _KIND_JOBS_END = 5, 6
# 成组落盘的文件里，文件头之后的第一条是「会话」记录（序号 0），写明 `sync group` 与 `sync_ms`；
# 逐次落盘的文件没有它。
_KIND_SESSION = 7
_U32 = struct.Struct("<I")


def _take_blobs(payload: bytes, at: int, count: int) -> tuple[list[bytes], int] | None:
    """从 `at` 起读 `count` 段带长度前缀（小端 u32）的字节；不够回 `None`。"""
    blobs = []
    for _ in range(count):
        if at + 4 > len(payload):
            return None
        (size,) = _U32.unpack_from(payload, at)
        at += 4
        if at + size > len(payload):
            return None
        blobs.append(payload[at : at + size])
        at += size
    return blobs, at


def split_jobs_begin(payload: bytes) -> tuple[bytes, list[bytes]] | None:
    """「批开始」的负载拆成（ABI 原文字节，每个作业的输入字节）；多一个、少一个字节都回 `None`。"""
    head = _take_blobs(payload, 0, 1)
    if head is None or head[1] + 4 > len(payload):
        return None
    (abi,), at = head
    (count,) = _U32.unpack_from(payload, at)
    rest = _take_blobs(payload, at + 4, count)
    if rest is None or rest[1] != len(payload):
        return None
    return abi, rest[0]


def split_jobs_end(payload: bytes) -> tuple[bytes, list[bytes]] | None:
    """「批结束」的负载拆成（整批的小结字节，每个作业的结局字节）；多一个、少一个字节都回 `None`。"""
    if len(payload) < 4:
        return None
    (count,) = _U32.unpack_from(payload, 0)
    head = _take_blobs(payload, 4, 1)
    if head is None:
        return None
    (summary,), at = head
    rest = _take_blobs(payload, at, count)
    if rest is None or rest[1] != len(payload):
        return None
    return summary, rest[0]


def _split_begin_payload(payload: bytes) -> tuple[bytes, bytes] | None:
    """「开始」记录的负载拆成（ABI 原文字节，输入字节）。

    负载短得放不下长度前缀、或长度前缀与实际长度对不上，回 `None`（调用方记一笔问题）。
    """
    if len(payload) < 4:
        return None
    (abi_len,) = struct.unpack_from("<I", payload, 0)
    if len(payload) < 4 + abi_len:
        return None
    return payload[4 : 4 + abi_len], payload[4 + abi_len :]


def _read_journal_v2(root: Path) -> tuple[list[Launch], list[str]]:
    """2026-10-31 起设备层写的单文件格式：一个会话一份追加写的 `journal.bin`。

    格式见 `crates/eager/src/journal.rs` 模块文档——这里的解析顺序与那份文档、以及
    `crates/eager/tests/support/mod.rs` 的 Rust 版解码器逐条对应（两边各自独立实现，互相印证不是抄同一份
    代码兑出同样的假阳性；两边与设备层真写出来的文件的往返见 `tests/rt/test_judge_eager_real_journal.py`）。

    一条「开始」记录没有紧跟着它自己的「结束」记录就是卡住的发射，不是问题——可能是干净地停在文件末尾，也可能
    是中间卡住一条（上一次 finish 的写失败，设备层没有因此作废，调用方下一次发射照常）：见到下一条「开始」时，
    先把上一条还没结束的记成卡住的发射，再继续认新的这条。

    真正的问题只有：尾部撕裂（字节不够拼出下一条完整记录）、校验不对、结束记录没有对应的开始或序号对不上、
    认不出的记录种类——撞见这几种就不再信后面的字节，退出扫描。序号跳号是例外：这条记录自己的帧是完整的（长度、
    校验都对），记一笔问题之后照样按实际序号接着认，不然一次良性的跳号（比如上一次「开始」自己的写失败、从没
    真正落盘）会连累它后面全部真实、完好的发射都读不出来。
    """
    path = root / JOURNAL_FILE_NAME
    try:
        data = path.read_bytes()
    except OSError as error:
        return [], [f"{JOURNAL_FILE_NAME} 读不了（{error.__class__.__name__}）"]
    if len(data) < 8 or data[:4] != _FILE_MAGIC:
        return [], ["文件头的魔数不对，或文件短于文件头：不是这个格式的日志文件，或被截断了"]
    problems: list[str] = []
    launches: list[Launch] = []
    pos = 8
    # 挂着没结束的：单次发射（序号，「开始」的负载），或一批（第一个序号，ABI 原文字节，各作业的输入字节）。
    open_begin: tuple[int, bytes] | None = None
    open_jobs: tuple[int, bytes, list[bytes]] | None = None
    expected_seq = 1

    def flush_stuck() -> None:
        nonlocal open_begin, open_jobs
        if open_begin is not None:
            seq, payload = open_begin
            open_begin = None
            split = _split_begin_payload(payload)
            if split is not None:
                abi_bytes, entry_bytes = split
                if launch := _launch_from_decoded_bytes(seq, entry_bytes, abi_bytes, None, problems):
                    launches.append(launch)
        if open_jobs is not None:
            first, abi_bytes, ins = open_jobs
            open_jobs = None
            for offset, entry_bytes in enumerate(ins):
                launch = _launch_from_decoded_bytes(first + offset, entry_bytes, abi_bytes, None, problems)
                if launch:
                    launches.append(launch)

    header_len = _FRAME_HEADER.size
    while pos != len(data):
        remaining = data[pos:]
        if len(remaining) < header_len:
            left = len(remaining)
            problems.append(f"尾部撕裂：还剩 {left} 字节，不够拼出一条记录的头部（{header_len} 字节）")
            break
        kind, seq, payload_len = _FRAME_HEADER.unpack_from(remaining, 0)
        frame_len = header_len + payload_len + 4
        if len(remaining) < frame_len:
            problems.append(f"尾部撕裂：发射 {seq:04d} 这条记录要 {frame_len} 字节，还剩 {len(remaining)}")
            break
        (crc_recorded,) = struct.unpack_from("<I", remaining, frame_len - 4)
        crc_actual = zlib.crc32(remaining[: frame_len - 4]) & 0xFFFFFFFF
        if crc_recorded != crc_actual:
            problems.append(
                f"发射 {seq:04d}：校验不对（记录里写的 0x{crc_recorded:08x}，重算的 0x{crc_actual:08x}）"
            )
            break
        payload = remaining[header_len : frame_len - 4]
        if kind == _KIND_SESSION and pos == 8:
            # 成组落盘的「会话」记录：模式由 `read_journal_mode` 读，这里跳过，不占发射的序号。
            pos += frame_len
            continue
        if kind in (_KIND_REPLAY_BEGIN, _KIND_REPLAY_END):
            # 图重放的聚合事件：不是这个函数要读的格式，跳过去，不碰 `expected_seq`（重放帧自己另编一路
            # 独立的序号）。
            pos += frame_len
            continue
        if kind in (_KIND_BEGIN, _KIND_JOBS_BEGIN):
            if seq != expected_seq:
                problems.append(f"发射 {seq:04d}：序号不连续，该是 {expected_seq:04d}（序号从 1 起，不回绕）")
            flush_stuck()
            if kind == _KIND_BEGIN:
                open_begin = (seq, payload)
                expected_seq = seq + 1
            else:
                split_jobs = split_jobs_begin(payload)
                if split_jobs is None:
                    problems.append(f"发射 {seq:04d}：批开始记录的负载拆不开")
                    break
                abi_bytes, ins = split_jobs
                open_jobs = (seq, abi_bytes, ins)
                expected_seq = seq + len(ins)
        elif kind == _KIND_JOBS_END:
            if open_jobs is None:
                problems.append(f"发射 {seq:04d}：批结束记录没有对应的批开始记录")
                flush_stuck()
                pos += frame_len
                continue
            first, abi_bytes, ins = open_jobs
            split_end = split_jobs_end(payload)
            if split_end is None:
                problems.append(f"发射 {seq:04d}：批结束记录的负载拆不开")
                break
            _summary, outs = split_end
            if first != seq or len(outs) != len(ins):
                problems.append(
                    f"发射 {seq:04d}：批结束记录（{len(outs)} 个作业）"
                    f"与批开始（{first:04d}，{len(ins)} 个作业）对不上"
                )
                flush_stuck()
                pos += frame_len
                continue
            open_jobs = None
            for offset, (entry_bytes, out_bytes) in enumerate(zip(ins, outs, strict=True)):
                at = first + offset
                launch = _launch_from_decoded_bytes(at, entry_bytes, abi_bytes, out_bytes, problems)
                if launch:
                    launches.append(launch)
        elif kind == _KIND_END:
            if open_begin is None:
                problems.append(f"发射 {seq:04d}：结束记录没有对应的开始记录")
                flush_stuck()
                pos += frame_len
                continue
            begin_seq, begin_payload = open_begin
            open_begin = None
            if begin_seq != seq:
                problems.append(f"发射 {seq:04d}：结束记录的序号与开始记录（{begin_seq:04d}）对不上")
                split = _split_begin_payload(begin_payload)
                if split is not None:
                    abi_bytes, entry_bytes = split
                    if launch := _launch_from_decoded_bytes(
                        begin_seq, entry_bytes, abi_bytes, None, problems
                    ):
                        launches.append(launch)
                pos += frame_len
                continue
            split = _split_begin_payload(begin_payload)
            if split is None:
                problems.append(f"发射 {seq:04d}：开始记录的负载解不出 ABI 原文与输入")
                break
            abi_bytes, entry_bytes = split
            if launch := _launch_from_decoded_bytes(seq, entry_bytes, abi_bytes, payload, problems):
                launches.append(launch)
        else:
            problems.append(f"发射 {seq:04d}：认不出的记录种类 {kind}")
            break
        pos += frame_len
    flush_stuck()
    return launches, problems


def read_journal_mode(root: Path) -> tuple[str, int | None]:
    """证据目录里发射日志的落盘模式：（`"each"`，None）是逐次落盘，（`"group"`，间隔毫秒）是成组落盘。

    成组落盘的文件头之后第一条是「会话」记录；没有这一条（含旧格式、读不了的）都按逐次落盘报，
    坏的由 `read_journal` 报。
    「会话」记录本身写坏了（校验不对、键不对）报（`"group?"`，None）：认不出就不当逐次落盘。
    """
    try:
        data = (root / JOURNAL_FILE_NAME).read_bytes()
    except OSError:
        return "each", None
    header_len = _FRAME_HEADER.size
    if len(data) < 8 + header_len or data[:4] != _FILE_MAGIC:
        return "each", None
    kind, _seq, payload_len = _FRAME_HEADER.unpack_from(data, 8)
    if kind != _KIND_SESSION:
        return "each", None
    end = 8 + header_len + payload_len
    if end + 4 > len(data):
        return "group?", None
    (crc,) = _U32.unpack_from(data, end)
    if zlib.crc32(data[8:end]) & 0xFFFFFFFF != crc:
        return "group?", None
    try:
        fields = dict(_lines(data[8 + header_len : end].decode("utf-8"), False))
    except ValueError:
        return "group?", None
    if fields.get("sync") != "group" or not re.fullmatch(r"[1-9][0-9]*", fields.get("sync_ms", "")):
        return "group?", None
    return "group", int(fields["sync_ms"])


def read_batch_summaries(root: Path) -> list[dict[str, str]]:
    """证据目录里每条「批结束」的整批小结（按出现的次序），键值同结局文本；只核帧的长度与校验，别的不核。

    读不了、不是这个格式的文件回空表：发射本身的问题由 `read_journal` 报，这里只给计时用。
    """
    try:
        data = (root / JOURNAL_FILE_NAME).read_bytes()
    except OSError:
        return []
    if len(data) < 8 or data[:4] != _FILE_MAGIC:
        return []
    summaries = []
    pos, header_len = 8, _FRAME_HEADER.size
    while pos + header_len <= len(data):
        kind, _seq, payload_len = _FRAME_HEADER.unpack_from(data, pos)
        frame_len = header_len + payload_len + 4
        if pos + frame_len > len(data):
            break
        frame = data[pos : pos + frame_len]
        (crc_recorded,) = struct.unpack_from("<I", frame, frame_len - 4)
        if zlib.crc32(frame[: frame_len - 4]) & 0xFFFFFFFF != crc_recorded:
            break
        if kind == _KIND_JOBS_END and (split := split_jobs_end(frame[header_len : frame_len - 4])):
            try:
                text = split[0].decode("utf-8")
            except ValueError:
                break
            summaries.append(dict(_lines(text, False)))
        pos += frame_len
    return summaries


def read_journal(root: Path) -> tuple[list[Launch], list[str]]:
    """读证据目录下的发射日志。

    单文件格式（`journal.bin`，2026-10-31 起设备层写的）优先；没有就看旧的逐目录格式（`launches/`，只读）；
    两样都没有就是日志没开。按序号排好的发射，加读不通的问题；没有结束记录的 out 为 None（含「卡住的发射」与
    「序号跳号／结束记录配不上」时被迫丢弃结局的那些——两者在 `out is None` 上看不出区别，要知道是哪一种看
    `problems`）。
    """
    if (root / JOURNAL_FILE_NAME).exists():
        return _read_journal_v2(root)
    if (root / "launches").is_dir():
        return _read_journal_legacy(root)
    return [], [f"没有 {JOURNAL_FILE_NAME} 也没有 launches/ 目录：发射日志没开，或这不是驱动留下的证据"]


def structure_problems(launch: Launch) -> list[str]:
    """in.txt 与 abi.txt 的结构（v2）：不合的是日志写坏了或被改过，不是守卫漏了；细则见 kabi_journal.py。

    不抛。
    """
    return kabi_journal.structure_problems(launch)


def guard_violations(launch: Launch) -> list[str]:
    """按设备层守卫与 kabi 编码的规则独立复核一次发射的记录；细则见 kabi_journal.py。

    只看取值违反了哪条规则；结构不全的不来这里。读不出的数抛 `kabi_journal.JournalError`（ValueError 的
    子类）。
    """
    return kabi_journal.contract_violations(launch)


# ---- 判卷框架：归类、必过清单、演练 ----


def _note(head: str, scope: str) -> str:
    """说明加范围，合起来不超过上限：太长就截说明，范围一个字也不丢。"""
    head = fold(head)
    room = NOTE_LIMIT - len(scope) - 1
    if len(head) > room:
        head = head[: max(room - 1, 0)] + "…"
    return f"{head}；{scope}"


@dataclass(frozen=True)
class Options:
    require: tuple[str, ...] = ()
    allow_fake: bool = False
    allow_unknown_drt: bool = False


@dataclass(frozen=True)
class Outcome:
    """一次判卷的结局：退出码、类、说明（判定行里的补充）、判定行之前给人看的报告行。"""

    code: int
    cls: str
    note: str
    lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class Case:
    """关口表里的一个 case：一条语句（加法 `x + y`，或一次拷贝往返）。"""

    name: str
    elements: int = 0  # add：bf16 元素数；0 是由证据文件的长度定（特殊值那一组）
    launches: int = 1  # 这条语句该发射几次（拷贝往返是 0）
    kind: str = "add"  # add｜copy
    nbytes: int = 0  # copy：字节数；视图类是视图自己的字节范围（零头不凑整）
    judged: bool = True  # False：只比对、入报告，不挂对错（特殊值）
    block: int = 0  # copy 的视图类：整块张量的字节数；0 是整块往返（in0 与 out 就是整块）
    offset: int = 0  # 视图类：视图的第一个字节在整块里的偏移（字节）
    #: K 类关口（judge_recipes.Shape）：这个 case 在它的 kernel 的做法下，证据文件该有几个字节、参照是什么、
    #: 输入合同是什么、差异怎么说；没给（别的关口）就是 bf16 加、文件长度按 2 × elements，老样子。
    shape: Any = None


@dataclass(frozen=True)
class Gate:
    """一个关口：必过检查项的清单与次序、判卷函数、case 表、允许的 allow_pending 与 expansion、条件项。

    条件项不进 `--require`：能判就判（确认的不通过与证据写坏了照常定论），没法判的只记一笔，不算必过项被跳过。
    """

    name: str
    items: tuple[str, ...]
    judge: Callable[[Gate, Path, Options], Outcome]
    cases: tuple[Case, ...] = ()
    #: 放行 pending 的开关（yes｜no）：这一关允许的写法。设备级的（驱动读设备层 `info()` 记在 meta.txt 里的
    #: `allow_pending`）与发射日志里逐次写的（`in.txt` 的 `allow_pending`，设备级的与这次发射自带的取「或」
    #: 之后的结果）都要在它里面。能力表的状态在设备层现行表里，判卷看不到；设备层只放行「全是 verified」或
    #: 开关开着的发射，所以 torch-dope 那一关（没有放行 pending 的口）要的是 no。
    allow_pending: tuple[str, ...] = ("yes",)
    #: 这一关允许的 expansion（single｜per_program）。
    expansions: tuple[str, ...] = ("single", "per_program")
    #: 真后端上成功的发射要有设备自报的耗时（`out.txt` 的 `device_ns`；钉的 dort 带设备自报耗时才有）：
    #: 窗口里的 kabi 关口要，老的几关（N1、往返、torch-dope 的 add）不要。假后端从来没有它，不要求。
    device_ns: bool = False
    conditional: tuple[str, ...] = ()

    def run(self, path: Path, options: Options) -> Outcome:
        return self.judge(self, path, options)


class Report:
    """收各检查项的问题，最后定一个结局：`add` 记一项的问题（None 是没判、跳过），`finish` 出判定。"""

    def __init__(self, gate: Gate, options: Options, backend: str) -> None:
        self.gate, self.options, self.backend = gate, options, backend
        self.found: dict[str, list[Problem] | None] = {}
        self.lines: list[str] = [f"关口 {gate.name}（后端 {backend}）"]
        self.summary = ""
        self.waived: list[str] = []  # 显式放行的东西：判定行里要看得出来，不能悄悄混过去

    def waive(self, what: str | None) -> None:
        if what:
            self.waived.append(what)

    def add(self, item: str, problems: list[Problem] | None) -> None:
        assert item in self.gate.items or item in self.gate.conditional, item
        self.found[item] = problems

    def _state(self, item: str) -> str:
        found = self.found.get(item)
        if found is None:
            return "SKIP"
        return ("FAIL" if any(code == 1 for code, _, _ in found) else "BLOCKED") if found else "PASS"

    def _pick(self, code: int) -> Problem | None:
        """必过项与条件项里按检查项的次序（必过项在前）取第一个退出码为 code 的问题。"""
        deciding = [item for item in self.gate.items if item in self.options.require]
        for item in (*deciding, *self.gate.conditional):
            for problem in self.found.get(item) or []:
                if problem[0] == code:
                    return problem
        return None

    def finish(self) -> Outcome:
        must = [item for item in self.gate.items if item in self.options.require]
        skipped = [item for item in self.gate.items if self.found.get(item) is None]
        states = [f"{item} {self._state(item)}" for item in self.gate.items]
        states += [f"{item} {self._state(item)}（非必过）" for item in self.gate.conditional]
        lines = [*self.lines, "检查项：" + "；".join(states)]
        for item in (*self.gate.items, *self.gate.conditional):
            for code, cls, why in self.found.get(item) or []:
                tail = "" if item in must or item in self.gate.conditional else "（不是必过项，不影响判定）"
                lines.append(f"  {item} {LABELS[code]} {cls}：{why}{tail}")
        chosen = self._pick(1) or self._pick(2)
        lost = [item for item in must if item in skipped]
        if chosen is None and lost:
            chosen = broken(f"必过项被跳过：{' '.join(lost)}（必过项的 skip 数要为 0）")
        code, cls, head = chosen or (0, "ok", self.summary)
        if self.backend == FAKE_BACKEND:  # 假后端的证据只能演练：标签只有 PASS 与 BLOCKED，类写 dry_run
            prefix = "演练：假后端的证据，不是板上的结果"
            head = f"{prefix}；{head}" if code == 0 else f"{prefix}；本来的结局是 {cls}：{head}"
            code, cls = (0 if code == 0 else 2), "dry_run"
        required = " ".join(must) or "无"
        scope = f"关口 {self.gate.name}；后端 {self.backend}；跳过 {len(skipped)} 项；必过 {required}"
        scope += "".join(f"；{what}" for what in self.waived)
        return Outcome(code, cls, _note(head, scope), tuple(lines))


def stop(gate: Gate, code: int, cls: str, why: str, backend: str = "未知") -> Outcome:
    """前面的问题大到不往下判：报告里只有标题与这个问题，说明里的跳过数是全部检查项。"""
    scope = f"关口 {gate.name}；后端 {backend}；跳过 {len(gate.items)} 项"
    return Outcome(code, cls, _note(why, scope), (f"关口 {gate.name}（后端 {backend}）", f"  {cls}：{why}"))


def stop_with(gate: Gate, code: int, cls: str, why: str) -> Outcome:
    """后端名读不到、但日志里已有确认的不通过：报这个不通过，说明里记着后端名是未知。"""
    return stop(gate, code, cls, why, "未知")


def opening(
    gate: Gate, options: Options, backend: str | None, problems: Sequence[str] = ()
) -> Report | Outcome:
    """先看后端名：不是 dort 的证据一律拒（假后端加 `--allow-fake` 才收）；收下的证据一律要求必过清单列全。

    必过清单列没列全是窗口命令与关口之间的一致性（计划写错了），不是设备事实：假后端的演练也查，
    `--allow-fake` 只放过「证据来自假后端」这一点；演练里判不出的计划错误，到真板上才被它拦住就晚了。
    """
    if backend is None:
        return stop(
            gate, 2, "evidence_incomplete", f"读不到证据的后端名：{'；'.join(problems) or '没有 backend'}"
        )
    if backend != BACKEND and not (backend == FAKE_BACKEND and options.allow_fake):
        hint = "；假后端的证据要加 --allow-fake 才收（判成 dry_run）" if backend == FAKE_BACKEND else ""
        why = f"证据的后端名是 {backend!r}，不是 {BACKEND}：不是板上的证据{hint}"
        return stop(gate, 1, "backend_mismatch", why, backend)
    missing = [item for item in gate.items if item not in options.require]
    if missing:
        why = f"必过清单（--require）没把关口 {gate.name} 的每一项列全：缺 {' '.join(missing)}"
        return stop(gate, 2, "precondition", why, backend)
    report = Report(gate, options, backend)
    report.add("backend", [])
    return report


def drt_problem(word: int | None, backend: str, options: Options) -> Problem | None:
    """DeviceRT 版本字闸：不在已知集（含读不到）判 env_blocked，除非显式放行；假后端没有版本字，不算。"""
    if options.allow_unknown_drt or (word is None and backend == FAKE_BACKEND):
        return None
    hint = "显式放行要先报负责人：--allow-unknown-drt"
    if word is None:
        return (2, "env_blocked", f"DeviceRT 版本字读不到：不知道板上跑的是什么（{hint}）")
    if word not in KNOWN_DRT_WORDS:
        known = " ".join(f"0x{known_word:08x}" for known_word in KNOWN_DRT_WORDS)
        return (2, "env_blocked", f"DeviceRT 版本字 0x{word:08x} 不在已知集 [{known}]（{hint}）")
    return None


def drt_waiver(word: int | None, backend: str, options: Options) -> str | None:
    """`--allow-unknown-drt` 真放行了什么（没放行就是 None）：判定行里要写出来，放行要先报负责人。"""
    if not options.allow_unknown_drt:
        return None
    if drt_problem(word, backend, replace(options, allow_unknown_drt=False)) is None:
        return None  # 版本字是已知的（或假后端本来就没有）：给了开关也没放行什么
    hint = "（--allow-unknown-drt，要先报负责人）"
    return (
        f"放行了读不到的 DeviceRT 版本字{hint}"
        if word is None
        else f"放行了 DeviceRT 版本字 0x{word:08x}{hint}"
    )


def version_word(text: str | None) -> int | None:
    """meta.txt 的 drt_version（0x 加十六进制，- 是读不到）读成数；写得不对也当读不到。"""
    return int(text, 16) if text is not None and re.fullmatch(r"0[xX][0-9a-fA-F]{1,8}", text) else None


def drt_reading(text: str | None) -> str:
    """meta.txt 的 drt_version 给人看的样子：原始值加解码加是不是已知版本；没有、读不到、写坏了就照实说。"""
    if text is None:
        return "meta.txt 里没有 drt_version"
    if text == "-":
        return "读不到（-）"
    word = version_word(text)
    return drt_words.describe(word) if word is not None else f"写坏了（{text!r}）"


# ---- 命令行外壳 ----


class UsageError(Exception):
    """命令行写错了：判成 BLOCKED precondition，不是 argparse 默认的退出。"""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise UsageError(message)


def build_parser(prog: str, gates: dict[str, Gate]) -> argparse.ArgumentParser:
    parser = _Parser(
        prog=prog,
        allow_abbrev=False,
        description="逐算子关口的判卷：只读证据目录下结论。退出码 0 PASS / 1 FAIL / 2 BLOCKED，末行是判定行；"
        "证据格式与判什么见 judge_eager_common.py 与本脚本开头的说明。",
    )
    parser.add_argument("evidence", nargs="?", metavar="证据目录", help="驱动或示例留下的证据目录（只读）")
    parser.add_argument("--gate", required=True, choices=sorted(gates), help="判哪个关口")
    parser.add_argument(
        "--backend",
        choices=[BACKEND],
        default=BACKEND,
        help="要判哪个后端的证据：只认 dort（假后端要加 --allow-fake）",
    )
    parser.add_argument(
        "--require", metavar="项名,项名,…", help="必过清单（必给，写死在窗口命令里）：关口的检查项名"
    )
    parser.add_argument(
        "--allow-fake", action="store_true", help="也收假后端的证据，判成 dry_run（演练，不是窗口的 PASS）"
    )
    parser.add_argument(
        "--allow-unknown-drt",
        action="store_true",
        help="放行不在已知集里的 DeviceRT 版本字；显式放行要先报负责人",
    )
    return parser


def parse_require(raw: str | None, gate: Gate) -> tuple[str, ...]:
    names = tuple(part.strip() for part in (raw or "").split(",") if part.strip())
    if not names:
        raise UsageError(
            f"要给 --require（必过清单，写死在窗口命令里；关口 {gate.name} 的项名：{' '.join(gate.items)}）"
        )
    conditional = [name for name in names if name in gate.conditional]
    if conditional:
        raise UsageError(
            f"--require 里的 {' '.join(conditional)} 在关口 {gate.name} 里不是必过项（条件项：能比就比，"
            f"比不了只记一笔），不要列进必过清单；关口 {gate.name} 的项名：{' '.join(gate.items)}"
        )
    unknown = [name for name in names if name not in gate.items]
    if unknown:
        raise UsageError(
            f"--require 里有不认识的项名 {unknown}；关口 {gate.name} 的项名：{' '.join(gate.items)}"
        )
    return names


def running_python() -> tuple[int, int, int]:
    """正在跑本脚本的解释器版本（测试里换成别的版本号，走低版本的那条路）。"""
    return (sys.version_info[0], sys.version_info[1], sys.version_info[2])


def python_problem(version: Sequence[int]) -> str | None:
    """解释器版本够不够：要 ≥ 3.10（zip(strict=True) 要它）；不够返回说明，够了回 None。"""
    if tuple(version[:2]) >= MIN_PYTHON:
        return None
    shown = ".".join(str(part) for part in version[:3])
    return (
        f"要 Python ≥ {MIN_PYTHON[0]}.{MIN_PYTHON[1]}，这个解释器（{sys.executable or 'python'}）是 {shown}："
        "macOS 自带的 /usr/bin/python3 是 3.9，不行；换 3.10 以上的再跑"
    )


def configure_streams() -> None:
    """标准输出与标准错误一律按 UTF-8 写：C 语言环境下默认编码写不出中文。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def emit(outcome: Outcome) -> int:
    """打报告与判定行（判定行最后）；返回退出码。

    判卷自己给出了写不出的（判定，类）配对：末行改写成 BLOCKED `script_error`，不能没有判定行。判定行没写出去
    （标准输出关了）时 PASS 不成立，改 2。
    """
    try:
        for line in outcome.lines:
            print(line)
        try:
            last = verdict_line(LABELS.get(outcome.code, ""), outcome.cls, outcome.note)
        except ValueError as error:
            why = f"判定行写不出来（退出码 {outcome.code}，类 {outcome.cls}）：{error}"
            outcome = Outcome(2, "script_error", why)
            last = verdict_line("BLOCKED", "script_error", why)
        print(last, flush=True)
    except OSError:
        return 2 if outcome.code == 0 else outcome.code
    return outcome.code


def run(args: argparse.Namespace, gates: dict[str, Gate]) -> Outcome:
    gate = gates[args.gate]
    if args.evidence is None:
        raise UsageError("要给证据目录")
    options = Options(parse_require(args.require, gate), args.allow_fake, args.allow_unknown_drt)
    return gate.run(Path(args.evidence), options)


def main(prog: str, gates: dict[str, Gate], argv: Sequence[str] | None = None) -> int:
    """入口。任何没想到的异常按 2 退出并写 script_error（Python 默认的 1 会被误读成 FAIL）。"""
    configure_streams()
    old = python_problem(running_python())
    if old:  # 版本不够：什么都不读，包括 --help（拿它查解释器）
        print(f"判卷脚本不能在这个解释器上跑：{old}", file=sys.stderr, flush=True)
        return emit(Outcome(2, "env_blocked", old))
    try:
        try:
            args = build_parser(prog, gates).parse_args(argv)
        except SystemExit as asked:  # --help：退出 0，不是一次运行
            return asked.code if isinstance(asked.code, int) else 2
        outcome = run(args, gates)
    except UsageError as error:
        usage = f"用法：{prog} --gate <关口> <证据目录> --require 项名,项名,…"
        outcome = Outcome(2, "precondition", f"用法错误：{error}", (usage,))
    except KeyboardInterrupt:
        outcome = Outcome(2, "script_error", "被中断（KeyboardInterrupt）")
    except Exception as bad:  # noqa: BLE001 - 脚本自己的毛病要按 2 退出，不能让默认的 1 被误读成 FAIL
        traceback.print_exc()
        outcome = Outcome(2, "script_error", f"{type(bad).__name__}: {bad}")
    return emit(outcome)


# ---- 驱动证据的通用判卷 ----

ITEMS_KERNEL = ("backend", "evidence", "launches", "elf_hash", "inputs", "outputs")
ITEMS_COPY = ("backend", "evidence", "launches", "inputs", "outputs")  # 往返不发 kernel，没有 elf_hash
ITEMS_ADD = (*ITEMS_KERNEL, "device_layer")

CASE_KEY = re.compile(
    r"case\.([0-9]+)\.(?:[a-z_]+|scalar\.[A-Za-z_][A-Za-z0-9_]*)"
)  # scalar.<名字>：这个 case 的标量实参


@dataclass
class CaseRecord:
    name: str
    outcome: str
    before: int
    after: int
    recorded: tuple[int, int] | None
    owned: list[Launch] = field(default_factory=list)  # 日志里分给这条语句的发射（计数里数着的）
    terminal: Launch | None = None  # 这条语句没成功的那次发射（result rejected 或故障）：计数不数它
    upload: tuple[int, int] | None = None  # 往返（拷贝类）成功的语句：设备层 upload_bytes 的前后读数
    download: tuple[int, int] | None = None  # 同上，download_bytes
    assembled: tuple[int, int] | None = None  # 驱动在发射前核哈希时看到的（装出来的）那一对；没写是 None
    checks: int | None = None  # 驱动记的：发射前的哈希核对看到了几次发射（hash_checks）；没写是 None

    @property
    def refused(self) -> str | None:
        return self.outcome.removeprefix("refused:") if self.outcome.startswith("refused:") else None

    @property
    def fault(self) -> str | None:
        """驱动记的故障结局（job_fault｜device_fault）；不是故障回 None。"""
        return self.outcome if self.outcome in FAULT_CLASSES else None

    @property
    def skipped(self) -> bool:
        return self.outcome == "skipped"

    @property
    def ran(self) -> bool:
        """发射成功、结果读回来了：只有这样的语句有 .want 与 .out，才比输出。"""
        return self.outcome == "ok"

    @property
    def stopped(self) -> bool:
        """被拒绝或出了故障：驱动该在这条语句停下。"""
        return self.refused is not None or self.fault is not None

    @property
    def entries(self) -> list[Launch]:
        """日志里这条语句名下的全部发射：计数里数着的，加没成功的那一次。"""
        return [*self.owned, *([self.terminal] if self.terminal else [])]


@dataclass
class Loaded:
    """读到的驱动证据：读得通的 case 前缀、发射日志，加判卷过程中顺手记下的东西。

    证据不全是常态：驱动在第一个不过的地方停下，故障之后更是不再发命令，失败的证据必然缺尾。所以这里不是
    「全读到或整个丢掉」：cases 是读得通的前缀；problems 是 evidence 项的问题（BLOCKED 一档，次序就是判定
    时的次序：头部的闸在前）；lines 是只给人看的附注。
    """

    cases: list[CaseRecord] = field(default_factory=list)
    files: dict[str, bytes] = field(default_factory=dict)
    journal: list[Launch] = field(default_factory=list)
    delta: int | None = None  # meta.txt 的 launch_delta；没写（或写坏了）是 None
    allow_pending: str | None = (
        None  # meta.txt 的 allow_pending（yes｜no）：窗口里发射带没带；没写（或写坏了）是 None
    )
    backend: str | None = None  # meta.txt 的 backend（dort｜fake）：读不到是 None
    cores_per_job: int | None = None  # meta.txt 的 cores_per_job（正整数）：没写（或写坏了）是 None
    complete: bool = False  # 关口表里的每条语句都有记录（含 skipped）
    problems: list[Problem] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    unclaimed: list[Launch] = field(default_factory=list)
    refs: dict[str, bytes] = field(default_factory=dict)
    compared: set[str] = field(default_factory=set)
    wrong: set[str] = field(default_factory=set)
    notes: dict[str, str] = field(default_factory=dict)  # 不挂对错的 case 的报告
    sequence: list[Problem] = field(default_factory=list)  # skipped 的次序不对的地方（证据对不上）


CASE_PARTS = ("name", "outcome", "launches_before", "launches_after")
BYTE_PARTS = ("upload_before", "upload_after", "download_before", "download_after")


def _count(text: str) -> int | None:
    return int(text) if re.fullmatch(r"[0-9]+", text) else None


def _gate_problems(meta: dict[str, str], options: Options) -> list[Problem]:
    """status 与 DeviceRT 版本字的闸：只看读得出来的键，不以别的键在不在为前提。"""
    found: list[Problem] = []
    if "status" in meta and meta["status"] != "Success":
        found.append(
            (2, "hardware_lifecycle_failure", f"open 之后 status() 是 {meta['status']!r}，不是 Success")
        )
    if "drt_version" in meta:
        text = meta["drt_version"]
        if text != "-" and not re.fullmatch(r"0[xX][0-9a-fA-F]{1,8}", text):
            found.append(broken(f"meta.txt 的 drt_version 要写 0x 开头的版本字或 -，写的是 {text!r}"))
        elif problem := drt_problem(
            None if text == "-" else int(text, 16), meta.get("backend", BACKEND), options
        ):
            found.append(problem)
    return found


def _header_problems(gate: Gate, meta: dict[str, str], options: Options) -> tuple[list[Problem], bool]:
    """meta.txt 的头部：关口名、status、版本字、launch_delta、case 键有没有越出关口表。

    回（问题，是不是这个关口的目录）。status 与版本字的闸独立判：驱动在闸上停下时头里只有 launch_delta = 0、
    还没有 case 记录（头里没有 launch_delta 的也照判）。问题的次序：闸在前，缺的键在后。
    """
    if meta.get("gate") not in (None, gate.name):  # 别的关口的目录：什么也不往下读
        return [broken(f"证据是关口 {meta['gate']!r} 的，不是 {gate.name!r} 的")], False
    found = _gate_problems(meta, options)
    missing = [key for key in ("gate", "backend", "status", "drt_version") if key not in meta]
    if missing:
        found.append(broken(f"meta.txt 缺 {' '.join(missing)}"))
    if "allow_pending" not in meta:
        found.append(
            broken("meta.txt 缺 allow_pending（yes｜no：窗口里发射带没带 allow_pending，要写进窗口记录）")
        )
    elif meta["allow_pending"] not in ("yes", "no"):
        found.append(broken(f"meta.txt 的 allow_pending 要写 yes 或 no，写的是 {meta['allow_pending']!r}"))
    if "cores_per_job" in meta and not re.fullmatch(r"[1-9][0-9]*", meta["cores_per_job"]):
        found.append(broken(f"meta.txt 的 cores_per_job 要是正整数，写的是 {meta['cores_per_job']!r}"))
    if "launch_delta" not in meta:
        found.append(broken("meta.txt 缺 launch_delta（开设备之后到收尾，发射计数的总增量）"))
    elif _count(meta["launch_delta"]) is None:
        found.append(broken(f"meta.txt 的 launch_delta 要是非负整数，写的是 {meta['launch_delta']!r}"))
    for key in meta:
        if key.startswith("case."):
            match = CASE_KEY.fullmatch(key)
            if not match or not 1 <= int(match[1]) <= len(gate.cases):
                found.append(broken(f"meta.txt 里有关口表之外的键 {key}"))
                break
    return found, True


def _case_record(k: int, case: Case, meta: dict[str, str]) -> CaseRecord | Problem | None:
    """第 k 条语句的记录；name、outcome、launches_before、launches_after 一个也没写是「没有记录」（None）。"""
    values = {part: meta.get(f"case.{k}.{part}") for part in CASE_PARTS}
    if all(value is None for value in values.values()):
        return None
    outcome = values["outcome"] or ""
    skipped = outcome == "skipped"
    lacking = [part for part in (CASE_PARTS[:2] if skipped else CASE_PARTS) if values[part] is None]
    if lacking:
        return broken(f"meta.txt 缺 case.{k} 的 {' '.join(lacking)}")
    if not skipped and not re.fullmatch(r"ok|refused:[a-z_]+|job_fault|device_fault", outcome):
        hint = "（被设备层拒绝的写 refused:<码>，码取自 Rejected 的 code）" if outcome == "rejected" else ""
        return broken(
            f"case {case.name} 的 outcome 要写 ok、refused:<码>、job_fault、device_fault 或 skipped，"
            f"写的是 {outcome!r}{hint}"
        )
    before, after = _count(values["launches_before"] or ""), _count(values["launches_after"] or "")
    if skipped:  # 没跑的语句：计数可以不写，写了就要都是非负整数、前后相等（没有发射）
        if values["name"] != case.name:
            return broken(f"meta.txt 的 case.{k} 写得不对：名字要是 {case.name}")
        if values["launches_before"] is None and values["launches_after"] is None:
            before = after = 0
        elif before is None or after is None:
            return broken(f"case {case.name} 记着 skipped（没有跑），发射计数要么都不写、要么都写成非负整数")
        elif after != before:
            return broken(f"case {case.name} 记着 skipped（没有跑），发射计数却是 {before}→{after}：涨了")
    elif values["name"] != case.name or before is None or after is None or after < before:
        return broken(f"meta.txt 的 case.{k} 写得不对：名字要是 {case.name}，计数要是前不大于后的非负整数")
    assert before is not None and after is not None
    recorded = None
    if (text := meta.get(f"case.{k}.recorded_elf_hash")) is not None:
        recorded = hash_pair(text)
        if recorded is None:
            return broken(f"case {case.name} 的 recorded_elf_hash 要写两个哈希（空格隔开），写的是 {text!r}")
    assembled = None
    if (text := meta.get(f"case.{k}.assembled_elf_hash")) is not None:
        assembled = hash_pair(text)
        if assembled is None:
            return broken(f"case {case.name} 的 assembled_elf_hash 要写两个哈希（空格隔开），写的是 {text!r}")
    checks = None
    if (text := meta.get(f"case.{k}.hash_checks")) is not None:
        checks = _count(text)
        if checks is None:
            return broken(f"case {case.name} 的 hash_checks 要写非负整数，写的是 {text!r}")
    record = CaseRecord(case.name, outcome, before, after, recorded, assembled=assembled, checks=checks)
    if case.kind == "copy" and outcome == "ok":  # 往返：字节真走了设备的证据是设备层搬成功的字节数
        if problem := _byte_readings(k, case, meta, record):
            return problem
    return record


def _byte_readings(k: int, case: Case, meta: dict[str, str], record: CaseRecord) -> Problem | None:
    """往返语句要记设备层 stats() 的 upload_bytes、download_bytes 在这条语句前后的读数。"""
    values = {part: meta.get(f"case.{k}.{part}") for part in BYTE_PARTS}
    if lacking := [part for part, value in values.items() if value is None]:
        return broken(
            f"meta.txt 缺 case.{k} 的 {' '.join(lacking)}"
            "（往返要记设备层 stats() 的 upload_bytes、download_bytes 在这条语句前后的读数）"
        )
    counts = {part: _count(value or "") for part, value in values.items()}
    if wrong := [part for part, count in counts.items() if count is None]:
        return broken(
            f"case {case.name} 的 {' '.join(wrong)} 要是非负整数，写的是 {[values[p] for p in wrong]}"
        )
    for direction in ("upload", "download"):
        before, after = counts[f"{direction}_before"], counts[f"{direction}_after"]
        assert before is not None and after is not None
        if after < before:
            return broken(f"case {case.name} 的 {direction}_after 比 {direction}_before 小：字节数不会往回走")
        setattr(record, direction, (before, after))
    return None


def _expected_size(case: Case, suffix: str = "") -> int | None:
    """这个 case 的文件该有几个字节；None 是由证据自己定（特殊值那一组）。

    视图类：`want` 与 `out` 是整块，别的（`in0`、`view`）是视图自己的字节范围。
    """
    if case.kind == "copy":
        return case.block if case.block and suffix in ("want", "out") else case.nbytes
    return 2 * case.elements or None


def _read_case_files(path: Path, case: Case, record: CaseRecord, files: dict[str, bytes]) -> Problem | None:
    if record.skipped:  # 没跑的语句什么文件也不要
        return None
    suffixes = ["in0"] if case.kind == "copy" else ["in0", "in1"]
    if record.ran:
        if case.block:  # 视图类：整块应有的字节、整块读回、读视图自己
            suffixes += ["want", "out", "view"]
        else:
            suffixes += ["out"] if case.kind == "copy" else ["want", "out"]
    size = _expected_size(case)
    for suffix in suffixes:
        name = f"{case.name}.{suffix}"
        try:
            files[name] = (path / name).read_bytes()
        except OSError as error:
            return broken(f"证据文件 {name} 缺或读不了（{error.__class__.__name__}）")
        if case.shape is not None:
            needed = case.shape.size_of(suffix)  # 各 kernel 的做法定长度（有的输入是空文件）
        else:
            needed = _expected_size(case, suffix) if case.block else size
        if needed is None:  # 长度由第一个文件定，要是 2 的正整数倍（bf16），后面的文件都要一样长
            size = len(files[name])
            if size == 0 or size % 2:
                return broken(f"证据文件 {name} 有 {size} 字节，要是 2 的正整数倍（bf16）")
        elif len(files[name]) != needed:
            return broken(f"证据文件 {name} 有 {len(files[name])} 字节，要 {needed}")
    return None


def _missing_tail(gate: Gate, k: int, meta: dict[str, str], loaded: Loaded) -> None:
    """从第 k 条语句起没有记录。

    后面又有记录的是缺了一段，记了一半的另算（证据对不上）；前面已有一条拒绝或故障的，是驱动在那里停下了，记一笔
    （它该记 skipped）；前面一切正常的，不知道驱动出了什么事（证据不全）。
    """
    names = [case.name for case in gate.cases[k - 1 :]]
    later = [
        j for j in range(k + 1, len(gate.cases) + 1) if any(f"case.{j}.{part}" in meta for part in CASE_PARTS)
    ]
    if later:
        listed = "、".join(f"case.{j}" for j in later)
        loaded.problems.append(broken(f"meta.txt 里没有 case.{k} 的任何记录，{listed} 却有：记录不能有缺口"))
        return
    stop = next((record for record in loaded.cases if record.stopped), None)
    if stop is None:
        why = f"meta.txt 里没有 case.{k} 的任何记录：没跑的语句要记 skipped"
        loaded.problems.append(broken(f"{why}（case.{k}.name 与 case.{k}.outcome = skipped）"))
    else:
        loaded.lines.append(
            f"  后面的 case 没有记录（驱动停在 case {stop.name}，该记 skipped）：{' '.join(names)}"
        )


def _read_cases(gate: Gate, path: Path, meta: dict[str, str], loaded: Loaded) -> None:
    """case 按前缀读：到第一个键或文件不全的 case 为止都算数。"""
    for k, case in enumerate(gate.cases, 1):
        record = _case_record(k, case, meta)
        if record is None:
            _missing_tail(gate, k, meta, loaded)
            return
        if isinstance(record, tuple):
            loaded.problems.append(record)
            return
        if problem := _read_case_files(path, case, record, loaded.files):
            loaded.problems.append(problem)
            return
        loaded.cases.append(record)
    loaded.complete = True


def load_driver_evidence(
    gate: Gate, path: Path, meta: dict[str, str], meta_problems: Sequence[str], options: Options
) -> Loaded:
    """meta.txt、各 case 的文件、发射日志读进来，核结构；读得通的部分都算数，读不通的记进 problems。

    meta.txt 本身写坏了（重键、不是「键 = 值」的行）就不信它的头部与 case 记录，发射日志照读。
    """
    loaded = Loaded(backend=meta.get("backend"))
    if meta_problems:  # meta.txt 写坏了：别处不信它，头部的闸只看读得出来的键
        loaded.problems.extend(_gate_problems(meta, options))
        loaded.problems.append(broken("；".join(meta_problems)))
    else:
        found, this_gate = _header_problems(gate, meta, options)
        loaded.problems.extend(found)
        if not this_gate:
            return loaded
        loaded.delta = _count(meta.get("launch_delta", ""))
        loaded.allow_pending = (
            meta.get("allow_pending") if meta.get("allow_pending") in ("yes", "no") else None
        )
        if re.fullmatch(r"[1-9][0-9]*", meta.get("cores_per_job", "")):
            loaded.cores_per_job = int(meta["cores_per_job"])
        _read_cases(gate, path, meta, loaded)
        loaded.sequence = _sequence_problems(loaded.cases)
    loaded.journal, problems = read_journal(path)
    mode, _ = read_journal_mode(path)
    if mode != "each":
        problems.append(
            f"发射日志是成组落盘的（{mode}）：判卷的证据要逐次落盘（eager.open 的 journal_sync 给 'each'），"
            "成组落盘只用于计时与性能跑"
        )
    if problems:
        loaded.problems.append(broken("；".join(problems[:4]) + ("……" if len(problems) > 4 else "")))
    loaded.unclaimed = _attribute(loaded.cases, loaded.journal)
    return loaded


def _closes(record: CaseRecord, entry: Launch) -> bool:
    """这条日志项是不是这条语句没成功的那次发射。

    记着故障的，认故障的结局（没写完的也认：收尾写不了就是这样）；记着被拒的，认同码的 result rejected。
    码是 evidence_incomplete 的有两种：发射做了而收尾写不了，计数涨了，那一条（没写完的）已经在它的增量里；
    后端报程序区满的拒绝而收尾又写不了，不数发射，增量是 0，日志里它那一次也没写完：增量里没分到发射的
    才认下一条没写完的。
    """
    if record.fault is not None:
        return entry.result is None or entry.result in FAULT_CLASSES
    if record.refused in DRIVER_REFUSALS:
        return False  # 驱动自己的码，没有发射：日志里要是有一条，那是没有语句认领的发射
    if record.refused == EVIDENCE_INCOMPLETE:
        return not record.owned and entry.result is None
    if record.refused is not None:
        return entry.result == "rejected" and (entry.out or {}).get("code") == record.refused
    return False


def _attribute(cases: Sequence[CaseRecord], journal: Sequence[Launch]) -> list[Launch]:
    """把日志里的发射分给语句，回没有语句认领的。

    launches 只数成功的发射，所以每条语句的计数增量只对应成功的那几条（result ok，或没写完的）；没成功的
    （被拒收、两级故障，与后端报程序区满的拒绝而收尾又写不了、日志里留下一条没写完的）计数不涨，按证据里的
    结局认领（见 _closes），不靠增量。
    """
    unclaimed: list[Launch] = []
    cursor = 0
    for record in cases:
        owned: list[Launch] = []
        while len(owned) < record.after - record.before and cursor < len(journal):
            entry = journal[cursor]
            cursor += 1
            (unclaimed if entry.result in TERMINAL_RESULTS else owned).append(entry)
        record.owned = owned
        nxt = journal[cursor] if cursor < len(journal) else None
        if nxt is not None and _closes(record, nxt):
            record.terminal = nxt
            cursor += 1
    return [*unclaimed, *journal[cursor:]]


def _sequence_problems(cases: Sequence[CaseRecord]) -> list[Problem]:
    """skipped 的次序：它前面要有一条被拒绝或出了故障的语句，它后面只许全是 skipped；不是，证据对不上。"""
    problems: list[Problem] = []
    stopped, first_skipped = False, ""
    for record in cases:
        if record.skipped:
            first_skipped = first_skipped or record.name
            if not stopped:
                why = (
                    f"case {record.name} 记着 skipped（没有跑），前面却没有记着拒绝或故障的语句："
                    "驱动没有停下的理由"
                )
                problems.append(broken(why))
        else:
            if first_skipped:
                why = (
                    f"case {record.name} 的 outcome 是 {record.outcome}（跑过），可前面的 case "
                    f"{first_skipped} 记着 skipped：skipped 之后只许全是 skipped"
                )
                problems.append(broken(why))
            stopped = stopped or record.stopped
    return problems


@dataclass
class Findings:
    """launches 项的问题，按档分开放：次序就是判定时的次序（故障、违反守卫、行为不符、证据对不上、被拒）。"""

    faults: list[Problem] = field(default_factory=list)
    contracts: list[Problem] = field(default_factory=list)
    behavior: list[Problem] = field(default_factory=list)
    unsound: list[Problem] = field(
        default_factory=list
    )  # 证据前后对不上：压过「被拒」，不能再宣称设备没被碰过
    refusals: list[Problem] = field(default_factory=list)

    def failures(self) -> list[Problem]:
        """确认的不通过（FAIL）：不论证据全不全都要报。

        故障里设备级排在作业级前面：同一份证据里两级并存（驱动该在第一次故障就停，没停才会这样）时，取更严的，
        不取先出现的——设备级故障要保现场，作业级的不碰板。
        """
        device = FAULT_CLASSES["device_fault"]
        # 稳定排序：同一级的仍按出现的次序
        by_level = sorted(self.faults, key=lambda problem: problem[1] != device)
        return [*by_level, *self.contracts, *self.behavior]

    def ordered(self) -> list[Problem]:
        return [*self.failures(), *self.unsound, *self.refusals]


def device_ns_problem(launch: Launch) -> str | None:
    """成功的发射的 `device_ns`：要有、是正整数、不超过作业数乘等待上限；不合回说明，合了回 None。"""
    text = (launch.out or {}).get("device_ns")
    if text is None:
        return "out.txt 里没有 device_ns（真后端成功的发射要有设备自报的耗时；不带设备自报耗时的 dort 没有）"
    if not re.fullmatch(r"[0-9]+", text) or int(text) == 0:
        return f"out.txt 的 device_ns 是 {text!r}，要是正整数（纳秒）"
    jobs = launch.jobs or 1
    if int(text) > jobs * JOB_WAIT_CAP_NS:
        return f"out.txt 的 device_ns 是 {text}，比 {jobs} 个作业的等待上限（30 s 一个）还长：单位或数不对"
    return None


def scan_journal(
    gate: Gate,
    journal: Sequence[Launch],
    claimed: set[int],
    found: Findings,
    *,
    device_ns: bool = False,
    device_level: str | None = None,
) -> None:
    """逐条读发射日志：故障、被拒收、违反守卫的规则、expansion、放行开关、jobs_done 与设备自报耗时。

    只看日志，不看 case 文件。`device_ns` 为真（真后端、这一关要）时，成功的发射都要有合理的 `device_ns`。
    `device_level` 是驱动在 meta.txt 里记的设备级放行开关（yes｜no；读不到是 None）：日志里每次发射写的
    allow_pending 是它与这次发射自带的开关取「或」之后的结果，所以设备级是 yes 的话每次都该写 yes。
    """
    for launch in journal:
        label = f"发射 {launch.seq:04d}"
        result = launch.out.get("result", "") if launch.out is not None else None
        if launch.out is None:
            found.unsound.append(broken(f"{label} 没有 out.txt：这次发射没有结束"))
        elif result in FAULT_CLASSES:
            code, message = launch.out.get("code", "无"), launch.out.get("message", "")
            found.faults.append(
                (1, FAULT_CLASSES[result], f"{label} 的结局是 {result}（码 {code}）：{message}")
            )
        elif result == "rejected":
            # begin 之后被设备层拒收、没有提交作业（不该被拒的被拒了）：BLOCKED other，补充写码与原文
            reason, message = launch.out.get("code"), launch.out.get("message", "")
            if not reason:
                why = f"{label} 的结局是 rejected，out.txt 里却没有 code 一行（rejected 一定有码）"
                found.unsound.append(broken(why))
            elif launch.seq not in claimed:
                why = f"{label} 被设备层拒收（{reason}）：{message}；没有哪条语句记着这次拒收（没有提交作业）"
                found.refusals.append((2, "other", why))
        elif result != "ok":
            found.unsound.append(broken(f"{label} 的 out.txt 里 result 是 {result!r}"))
        if damaged := structure_problems(launch):  # 日志写坏了或被改过：守卫规则无从核起，证据对不上
            more = "……" if len(damaged) > 4 else ""
            found.unsound.append(broken(f"{label}：{'；'.join(damaged[:4])}{more}"))
            continue
        try:
            found.contracts.extend(
                (1, "contract_violation", f"{label}：{why}") for why in guard_violations(launch)
            )
        except (ValueError, IndexError) as error:
            found.unsound.append(broken(f"{label} 的 in.txt 或 abi.txt 里有读不出的数（{error}）"))
        if launch.expansion not in gate.expansions:
            why = f"expansion {launch.expansion!r} 不是这一关允许的 {'、'.join(gate.expansions)}"
            found.behavior.append((1, "behavior_mismatch", f"{label}：{why}"))
        pending = launch.allow_pending
        if pending is not None and pending not in gate.allow_pending:
            why = f"日志里写的 allow_pending 是 {pending}，这一关要 {'、'.join(gate.allow_pending)}"
            found.contracts.append(
                (1, "contract_violation", f"{label}：{why}（没有放行 pending 的口的那一关不许放行它）")
            )
        if device_level == "yes" and pending == "no":
            why = (
                "meta.txt 记着设备级的 allow_pending 是 yes（设备级开着，每次发射都该写 yes），"
                "这次日志里写的却是 no：日志或驱动的记录被改过"
            )
            found.unsound.append(broken(f"{label}：{why}"))
        if result == "ok":
            jobs, done = launch.jobs, (launch.out or {}).get("jobs_done", "")
            if not re.fullmatch(r"[0-9]+", done) or int(done) != jobs:
                why = f"成功的发射 jobs_done 是 {done!r}，要等于 jobs {jobs}"
                found.behavior.append((1, "behavior_mismatch", f"{label}：{why}"))
            if device_ns and (slow := device_ns_problem(launch)):
                found.behavior.append((1, "behavior_mismatch", f"{label}：{slow}"))


def mismatch_note(name: str, recorded: tuple[int, int], assembled: tuple[int, int] | None = None) -> str:
    """驱动在发射之前自己拒了这条语句：说给判定行的一句。窗前记下的那一对写出来。

    驱动记着装出来的那一对（`assembled_elf_hash`）就一起写出来；没有这个键（老驱动），装出来的那一对不在证据
    里，说明去驱动的标准输出与它的末行看。
    """
    head = (
        f"case {name}：驱动在发射之前自己拒了这条语句（refused:{ELF_HASH_MISMATCH}，驱动自己的码，"
        "不是设备层的拒绝）：装出来的两核哈希"
    )
    if assembled is not None:
        return (
            f"{head} {hash_text(assembled)} 与窗前记下的 {hash_text(recorded)} 不符，"
            "不拿没演练过的 ELF 上板，没有发射，计数不涨"
        )
    return (
        f"{head}与窗前记下的 {hash_text(recorded)} 不符，"
        "不拿没演练过的 ELF 上板，没有发射，计数不涨；装出来的那一对不在证据里，"
        f"看驱动的标准输出（elf_hash {name} …）与它的末行"
    )


GRID_NUM = "num_programs_x"
GRID_ID = "program_id_x"


def expected_launches(case: Case, record: CaseRecord, loaded: Loaded) -> tuple[int, Problem | None]:
    """这条语句该发射几次，以及证据里对不上的地方（有就是证据写坏了，判 BLOCKED）。

    关口表里的 `case.launches` 是「一条语句一次发射」（旧 launcher、桩链）。CalVX 1.0 的 launcher
    一次调用按作业逐个发射，一条加法语句是 ⌈program 数 ÷ cores_per_job⌉ 次：program 数取自这条语句第一次
    发射的 in.txt 实参 `num_programs_x`（普通 i32 实参，按名字认），cores_per_job 取自 meta.txt；都不写死。
    日志里没有这条语句的发射（一次也没发）、或记录里没有网格参数，就仍是关口表里的次数。
    """
    if case.kind != "add" or not record.owned:
        return case.launches, None
    programs: list[int] = []
    for launch in record.owned:
        try:
            values = {arg["name"]: arg["value"] for arg in kabi_journal.entry_args(launch)}
        except kabi_journal.JournalError:
            return case.launches, None  # 日志写坏了：结构问题在别处报
        if GRID_NUM not in values:
            if programs:
                why = f"发射 {launch.seq:04d} 的记录没有 {GRID_NUM}，这条语句前面的发射有（记录形状不一致）"
                return case.launches, broken(f"case {case.name}：{why}")
            return case.launches, None
        programs.append(values[GRID_NUM])
    if len(set(programs)) != 1:
        why = f"这条语句各次发射的 {GRID_NUM} 不一致（{sorted(set(programs))}），没法定该发几次"
        return len(record.owned), broken(f"case {case.name}：{why}")
    total = programs[0]
    if total < 1 or (case.elements and total > case.elements):
        why = f"{GRID_NUM} 是 {total}，要在 1 到元素数 {case.elements} 之间"
        return len(record.owned), broken(f"case {case.name}：{why}")
    if loaded.cores_per_job is None:
        why = f"记录里带 {GRID_NUM}（按作业发射），meta.txt 没写（或写坏了）cores_per_job，没法算该发几次"
        return len(record.owned), broken(f"case {case.name}：{why}")
    return -(-total // loaded.cores_per_job), None


def job_ids_problem(case: Case, record: CaseRecord) -> str | None:
    """按作业发射的语句：各次发射的作业号 `program_id_x` 依次是 0、1、2……（发全了、没重发、没跳）。"""
    seen: list[int] = []
    for launch in record.owned:
        try:
            values = {arg["name"]: arg["value"] for arg in kabi_journal.entry_args(launch)}
        except kabi_journal.JournalError:
            return None
        if GRID_ID not in values:
            return None
        seen.append(values[GRID_ID])
    if seen and seen != list(range(len(seen))):
        return f"case {case.name}：各次发射的作业号 {GRID_ID} 是 {seen}，要依次是 0 到 {len(seen) - 1}"
    return None


def check_launches(gate: Gate, loaded: Loaded) -> list[Problem]:
    """每条读得通的语句的计数与结局，加发射日志里的每一条；对账（没有认领的发射、总增量）要证据全了才做。"""
    found = Findings(unsound=list(loaded.sequence))
    if loaded.allow_pending is not None and loaded.allow_pending not in gate.allow_pending:
        want = "、".join(gate.allow_pending)
        why = f"meta.txt 记着设备级的 allow_pending 是 {loaded.allow_pending}，这一关要 {want}"
        found.contracts.append((1, "contract_violation", f"{why}（没有放行 pending 的口的那一关不许放行它）"))
    total = 0
    claimed = {record.terminal.seq for record in loaded.cases if record.terminal}
    for case, record in zip(gate.cases, loaded.cases, strict=False):
        delta = record.after - record.before
        total += delta
        if record.skipped:  # 没跑：没有发射可核，次序对不对已经在 loaded.sequence 里
            continue
        expected, grid_problem = expected_launches(case, record, loaded)
        if grid_problem is not None:
            found.unsound.append(grid_problem)
        if len(record.owned) < delta:
            why = f"发射计数涨了 {delta}，日志里只找到 {len(record.owned)} 条成功的发射记录（只数成功的发射）"
            found.unsound.append(broken(f"case {case.name}：{why}"))
        if record.refused == EVIDENCE_INCOMPLETE:
            # 这次发射的日志没写全：设备被碰过但没坏，不是设备故障，也不是设备没被碰过的拒绝。
            # 这个码有两种出处：发射做了而收尾写不了（计数涨了），后端报程序区满的拒绝而收尾又写不了
            # （那一支不数发射）；不预设是哪一种
            why = (
                f"case {case.name}：这次发射的日志没写全（{EVIDENCE_INCOMPLETE}）：设备被碰过但没坏；"
                "没有证据就没有判"
            )
            if delta not in (0, expected):
                why += (
                    f"；发射计数的增量是 {delta}，这个码只会出在发射做了而收尾写不了（+{expected}）"
                    "或后端报程序区满的拒绝而收尾写不了（+0，那一支不数发射）"
                )
            found.unsound.append(broken(why))
        elif record.refused in PRECONDITION_REFUSALS:
            # 驱动在发射之前自己拒的（原因见 PRECONDITION_REFUSALS）：没有发射、计数不涨、日志里没有这次发射
            note = (
                f"case {case.name}：驱动在发射之前自己拒了这条语句（refused:{record.refused}，"
                f"驱动自己的码，不是设备层的拒绝）：{PRECONDITION_REFUSALS[record.refused]}；没有发射，计数不涨"
            )
            found.refusals.append((2, "precondition", note))
            if delta:
                found.unsound.append(
                    broken(f"case {case.name} 记着发射之前被驱动拒了，发射计数却涨了 {delta}")
                )
        elif record.refused == ELF_HASH_MISMATCH:
            # 驱动在发射之前自己拒的：装出来的两核哈希与窗前记下的不同，不拿没演练过的 ELF 上板。没有发射：
            # 计数不涨，日志里没有这次发射。输入上传过设备，所以不说设备没被碰过；也不是设备层的拒绝。
            if record.recorded is None:
                why = (
                    f"case {case.name} 记着 refused:{ELF_HASH_MISMATCH}，可证据里没有它的 recorded_elf_hash："
                    "没有窗前记下的哈希可对"
                )
                found.unsound.append(broken(why))
            else:
                found.refusals.append(
                    (2, "precondition", mismatch_note(case.name, record.recorded, record.assembled))
                )
            if delta:
                found.unsound.append(
                    broken(f"case {case.name} 记着发射之前被驱动拒了，发射计数却涨了 {delta}")
                )
        elif record.fault is not None:
            # 驱动接住的故障。日志里有同级的结局就以日志的为准（在 scan_journal 里报，带码与原文）；日志里没有
            # 这次发射（往返类不发 kernel）、没写完、或与驱动记的不是同一级，照驱动记的，两边不同级取更严的
            entry = record.terminal
            seen = entry.result if entry is not None else None
            if seen != record.fault:
                word = "device_fault" if "device_fault" in (record.fault, seen) else "job_fault"
                if entry is None:
                    where = NO_JOURNAL_COPY if case.kind == "copy" else NO_JOURNAL_LAUNCH
                elif seen is None:
                    where = f"发射 {entry.seq:04d} 在日志里没有结局"
                else:
                    where = f"日志里发射 {entry.seq:04d} 的结局是 {seen}，与驱动记的不是同一级，取更严的"
                level = FAULT_LEVELS[record.fault]
                why = f"case {case.name}：驱动记着这条语句出了{level}故障（{record.fault}；{where}）"
                found.faults.append((1, FAULT_CLASSES[word], why))
        elif record.refused is not None and record.terminal is not None:
            out = record.terminal.out or {}
            note = (
                f"case {case.name}：这条语句被设备层拒收（{record.refused}）：{out.get('message', '')}；"
                f"发射 {record.terminal.seq:04d} 在 begin 之后被拒收、没有提交作业（日志里是 result "
                "rejected），计数不涨"
            )
            found.refusals.append((2, "other", note))
            if delta:
                found.unsound.append(broken(f"case {case.name} 记着被拒，发射计数却涨了 {delta}"))
        elif record.refused is not None:
            note = f"case {case.name}：这条语句被守卫同步拒绝（{record.refused}），设备没被碰过"
            found.refusals.append((2, "other", note))
            if delta:
                found.unsound.append(broken(f"case {case.name} 记着被拒，发射计数却涨了 {delta}"))
        elif delta != expected:
            more = "多发了" if delta > expected else "没有经设备 kernel 执行（回退 CPU 也是这个样子）"
            note = f"case {case.name}：发射计数的增量是 {delta}，期望 {expected}（{more}）"
            found.behavior.append((1, "behavior_mismatch", note))
        elif grid_problem is None and (ids := job_ids_problem(case, record)):
            found.behavior.append((1, "behavior_mismatch", ids))
        if record.ran and case.kind != "copy" and record.checks not in (None, 1):
            # 驱动在发射之前核哈希：核对只核第一次发射，一条 kernel 语句该恰好看到一次。与发射计数同账、同类，
            # 写在发射计数那一条之后；写法与驱动一致
            how = (
                "这条语句的发射没经过核对（或没有发射）"
                if not record.checks
                else "第二次起的发射没核，也不会被拒"
            )
            why = f"发射前的哈希核对看到 {record.checks} 次发射，要恰是 1 次（只核第一次）：{how}"
            found.behavior.append((1, "behavior_mismatch", f"case {case.name}：{why}"))
        if record.ran and case.kind == "copy":  # 往返：字节真走了设备（设备层搬成功的字节数涨了张量那么多）
            for label, pair in (("upload_bytes", record.upload), ("download_bytes", record.download)):
                grew = pair[1] - pair[0] if pair is not None else None
                if grew != case.nbytes:
                    fell_back = "字节没有走设备，回退主机也是这个样子"
                    why = f"设备层的 {label} 涨了 {grew}，期望 {case.nbytes}（{fell_back}）"
                    found.behavior.append((1, "behavior_mismatch", f"case {case.name}：{why}"))
    on_board = gate.device_ns and loaded.backend == BACKEND  # 真后端才要设备自报的耗时（假后端没有）
    scan_journal(gate, loaded.journal, claimed, found, device_ns=on_board, device_level=loaded.allow_pending)
    if loaded.complete:
        if loaded.unclaimed:
            seqs = " ".join(f"{launch.seq:04d}" for launch in loaded.unclaimed)
            hint = (
                "；有语句记着被拒，被拒的发射可能其实进了设备" if any(r.refused for r in loaded.cases) else ""
            )
            found.unsound.append(
                broken(f"日志里有 {len(loaded.unclaimed)} 次没有计数交代的发射（{seqs}）{hint}")
            )
        if loaded.delta is not None and total != loaded.delta:
            found.unsound.append(
                broken(f"各条语句的计数增量加起来是 {total}，meta.txt 的 launch_delta 是 {loaded.delta}")
            )
    return found.ordered()


def check_elf_hash(loaded: Loaded) -> list[Problem] | None:
    """每次发射的 elf_hash 与窗前记下的逐个相同；有发射的 case 里有没记哈希的，没法逐个比，这一项跳过。"""
    problems: list[Problem] = []
    uncomparable = False
    for record in loaded.cases:
        if record.recorded is None:
            uncomparable |= bool(record.entries)
            continue
        for launch in record.entries:
            if launch.elf_hash != record.recorded:
                note = (
                    f"case {record.name} 发射 {launch.seq:04d} 的 elf_hash 是 {hash_text(launch.elf_hash)}，"
                    f"窗前记下的是 {hash_text(record.recorded)}（产物变了，要重新装配并重记）"
                )
                problems.append(broken(note))
    return None if uncomparable and not problems else problems


def copy_source_problem(name: str, data: bytes) -> Problem | None:
    """往返的源数据不能全是 0、也不能几乎没有变化：设备内存刚分出来多半是 0，源数据也是 0 就看不出搬没搬。"""
    if not any(data):
        return block("precondition", f"输入越界：case {name} 的源数据全是 0，往返搬没搬看不出来；不下结论")
    sample = data[:4096]
    if len(data) >= 256 and len(set(sample)) < 16:
        why = f"前 {len(sample)} 字节只有 {len(set(sample))} 种取值"
        return block("precondition", f"输入越界：case {name} 的源数据几乎没有变化（{why}）；不下结论")
    return None


def sentinel_problems(case: Case, want: bytes) -> list[Problem]:
    """视图类 case 的哨兵（整块里视图两侧的字节）不能有 0 字节：设备内存刚分出来多半是 0，被零盖掉看不出。"""
    sentinels = want[: case.offset] + want[case.offset + case.nbytes :]
    if 0 not in sentinels:
        return []
    why = f"case {case.name} 的哨兵（整块里视图两侧的字节）里有 0 字节，被零盖掉看不出邻居被碰"
    return [block("precondition", f"输入越界：{why}；不下结论")]


def view_reference_problem(case: Case, segment: bytes, want: bytes) -> Problem | None:
    """整块应有的字节里，表里记的偏移处要就是写进视图的那一段：不是，驱动没在这个起址上写，对不上，不下结论。"""
    start, end = case.offset, case.offset + case.nbytes
    if want[start:end] == segment:
        return None
    where = f"字节 {start} 起的 {case.nbytes} 字节"
    why = f"case {case.name} 的整块应有字节（want）里，{where}不是写进视图的那一段（in0）"
    return broken(f"{why}：两份对不上（视图要从这个偏移起），不下结论")


def view_location(case: Case, got: bytes, want: bytes) -> str:
    """整块里第一处不同在视图的哪里：前面、里面（第几个字节）、后面。"""
    index = next(i for i, (a, b) in enumerate(zip(got, want, strict=True)) if a != b)
    start, end = case.offset, case.offset + case.nbytes
    if index < start:
        return f"第一处不同在视图前面（视图自字节 {start} 起 {case.nbytes} 字节）：视图前面紧挨着的字节被碰了"
    if index >= end:
        return f"第一处不同在视图后面（视图自字节 {start} 起 {case.nbytes} 字节）：视图后面紧挨着的字节被碰了"
    return f"第一处不同在视图里（第 {index - start} 个字节）：写进视图的那一段没写对"


def special_report(a: bytes, b: bytes, want: bytes, got: bytes) -> str:
    """不挂对错的 case：设备读回的结果与 torch CPU 的结果逐元素比（NaN 只比是不是 NaN），写成一句报告。"""
    first, second, expected, actual = (unpack_words(data) for data in (a, b, want, got))
    classes = "、".join(sorted({value_class(word) for word in first + second}))
    diffs = [i for i, (x, y) in enumerate(zip(actual, expected, strict=True)) if not same_bf16(x, y)]
    shown = "；".join(
        f"下标 {i} 设备 0x{actual[i]:04x}、CPU 0x{expected[i]:04x}（输入 0x{first[i]:04x} 0x{second[i]:04x}）"
        for i in diffs[:3]
    )
    return (
        f"特殊值 {len(actual)} 个元素（输入含 {classes}）；设备与 torch CPU 不同 {len(diffs)} 个"
        f"（NaN 只比是不是 NaN）{'：' + shown if shown else ''}；入报告，不挂对错"
    )


def check_inputs(gate: Gate, loaded: Loaded) -> list[Problem]:
    bounds: list[Problem] = []
    references: list[Problem] = []
    for case, record in zip(gate.cases, loaded.cases, strict=False):
        if not record.ran:  # 被拒绝、出了故障、没跑的语句没有结果可比
            continue
        name = record.name
        if case.kind == "copy":
            source = loaded.files[f"{name}.in0"]
            if problem := copy_source_problem(name, source):
                bounds.append(problem)
            if case.block:  # 视图类：比对的对象是整块应有的字节
                want = loaded.files[f"{name}.want"]
                bounds += sentinel_problems(case, want)
                if problem := view_reference_problem(case, source, want):
                    references.append(problem)
                loaded.refs[name] = want
            else:
                loaded.refs[name] = source
            continue
        first, second, want = (loaded.files[f"{name}.{suffix}"] for suffix in ("in0", "in1", "want"))
        if not case.judged:
            loaded.refs[name] = want  # 不判分的 case：拿 torch CPU 的结果当比对的对象
            continue
        if case.shape is not None:  # K 类：参照与输入合同按这个 kernel 的做法
            bounds += case.shape.operand_problems(name, first, second)
            try:
                if problem := case.shape.reference_problem(name, first, second, want):
                    references.append(problem)
                loaded.refs[name] = case.shape.reference(first, second)
            except ReferenceUnavailable as error:
                bounds.append(block("env_blocked", f"case {name}：{error}"))
                loaded.refs[name] = (
                    want  # 判卷自己的参照算不出来：不下结论，留着驱动存的当占位（这一关不会判对）
                )
            continue
        bounds += operand_problems(name, first, second)
        if problem := reference_problem(name, first, second, want):
            references.append(problem)
        loaded.refs[name] = pack_words(bf16_add_words(unpack_words(first), unpack_words(second)))
    return bounds + references


def check_outputs(gate: Gate, loaded: Loaded) -> list[Problem]:
    problems: list[Problem] = []
    for case, record in zip(gate.cases, loaded.cases, strict=False):
        if not record.ran:
            continue
        name = record.name
        got, want = loaded.files[f"{name}.out"], loaded.refs[name]
        loaded.compared.add(name)
        if not case.judged:
            first, second = loaded.files[f"{name}.in0"], loaded.files[f"{name}.in1"]
            loaded.notes[name] = special_report(first, second, want, got)
        elif got != want:
            loaded.wrong.add(name)
            diff = first_byte_diff if case.kind == "copy" else first_diff
            if case.shape is not None:
                diff = case.shape.diff_note
            note = diff(f"case {name}" + ("，整块读回" if case.block else ""), got, want)
            if case.block:
                note += "；" + view_location(case, got, want)
            problems.append(fail("numeric_mismatch", note))
        if case.block and (back := loaded.files[f"{name}.view"]) != loaded.files[f"{name}.in0"]:
            loaded.wrong.add(name)  # 整块对，读视图自己（下载从视图的起址起）读回来的不是写进去的
            note = first_byte_diff(f"case {name}，读视图自己", back, loaded.files[f"{name}.in0"])
            problems.append(fail("numeric_mismatch", note))
    return problems


def check_device_layer(meta: dict[str, str]) -> list[Problem] | None:
    """torch-dope 与 Triton 的 launcher 共用同一个设备层：驱动记 eager_current_is_same；没记就是没判。"""
    said = meta.get("eager_current_is_same")
    if said is None:
        return None
    if said not in ("yes", "no"):
        return [broken(f"meta.txt 的 eager_current_is_same 要写 yes 或 no，写的是 {said!r}")]
    if said == "no":
        why = "eager_current_is_same 是 no：torch-dope 与 launcher 不是同一个设备层（多了第二个发地址的地方）"
        return [fail("behavior_mismatch", why)]
    return []


def case_lines(gate: Gate, loaded: Loaded) -> list[str]:
    lines = []
    stopped_at = ""  # 第一条被拒绝或出了故障的语句
    for case, record in zip(gate.cases, loaded.cases, strict=False):
        if record.skipped:
            hint = f"驱动在 case {stopped_at} 停下了" if stopped_at else "前面没有拒绝或故障，不该有 skipped"
            lines.append(f"  case {case.name}：没有跑（skipped）：{hint}")
            continue
        stopped_at = stopped_at or (case.name if record.stopped else "")
        if record.fault is not None:
            entry = record.terminal
            where = NO_JOURNAL_COPY if case.kind == "copy" else NO_JOURNAL_LAUNCH
            if entry is not None:
                where = f"发射 {entry.seq:04d} 的结局是 {entry.result or '没有结局'}"
            level = FAULT_LEVELS[record.fault]
            lines.append(
                f"  case {case.name}：出了{level}故障（驱动记的 {record.fault}），{where}，不算成功的发射"
            )
            continue
        if record.refused == EVIDENCE_INCOMPLETE:
            lines.append(
                f"  case {case.name}：这次发射的日志没写全（{EVIDENCE_INCOMPLETE}），不是设备故障；"
                f"发射计数 {record.before}→{record.after}"
            )
            continue
        if record.refused in DRIVER_REFUSALS:
            lines.append(
                f"  case {case.name}：驱动在发射之前自己拒了这条语句（refused:{record.refused}），"
                f"没有发射；发射计数 {record.before}→{record.after}"
            )
            continue
        if record.terminal is not None:
            seq = f"{record.terminal.seq:04d}"
            why = f"被设备层拒收（{record.refused}），发射 {seq} 的结局是 rejected，不算成功的发射"
            lines.append(f"  case {case.name}：{why}")
            continue
        if record.refused is not None:
            lines.append(f"  case {case.name}：被守卫拒绝（{record.refused}），没有发射")
            continue
        wanted = expected_launches(case, record, loaded)[0]
        parts = [f"发射计数 {record.before}→{record.after}（期望 +{wanted}）"]
        if record.upload is not None and record.download is not None:
            up, down = record.upload[1] - record.upload[0], record.download[1] - record.download[0]
            parts.append(f"上传 +{up} 字节、下载 +{down} 字节（期望各 +{case.nbytes}）")
        if case.block:
            parts.append(f"整块 {case.block} 字节里自字节 {case.offset} 起的 {case.nbytes} 字节是视图")
        if "elf_hash" in gate.items:
            hashes = "、".join(hash_text(launch.elf_hash) for launch in record.entries) or "无"
            parts.append(f"elf_hash {hashes}（窗前记 {hash_text(record.recorded)}）")
        if record.name in loaded.notes:
            parts.append(loaded.notes[record.name])
        elif record.name in loaded.wrong:
            parts.append("输出与参照不同")
        else:
            parts.append("输出与参照逐位相同" if record.name in loaded.compared else "输出未判")
        lines.append(f"  case {case.name}：" + "；".join(parts))
    return lines


def _faults_without_backend(
    gate: Gate, path: Path, stop: Outcome, meta: dict[str, str], problems: Sequence[str], options: Options
) -> Outcome:
    """meta.txt 里读不到后端名：照样看发射日志与头部读得出来的闸。

    日志里确认的不通过（故障、违反守卫）不能被「读不到」盖住；status 不是 Success、版本字不在已知集（头部的
    闸，独立判）同样不能：保现场的类不被「读不到后端名」顶替。次序：确认的不通过在前，闸在后，都没有才是
    证据不全。
    """
    journal, _ = read_journal(path)
    found = Findings()
    scan_journal(gate, journal, set(), found)
    decided = [*found.failures(), *_gate_problems(meta, options)]
    if not decided:
        return stop
    code, cls, why = decided[0]
    reason = "；".join(problems) or "没有 backend"
    return stop_with(gate, code, cls, f"{why}（另：后端名读不到——{reason}）")


#: 通用的驱动证据判卷自己管的检查项；关口另有的项由 `extras` 给。
STANDARD_ITEMS = (*ITEMS_ADD,)
#: `extras(meta, loaded)` 的返回：检查项名 → 问题（None 是没判）；名字以 `_extra` 结尾的是追加给同名
#: 基础项的问题（`inputs_extra` 追加给 `inputs`）。
Extras = Callable[[dict[str, str], "Loaded"], dict[str, list[Problem] | None]]


def judge_driver_gate(gate: Gate, path: Path, options: Options, extras: Extras | None = None) -> Outcome:
    meta, problems = read_meta(path / "meta.txt")
    report = opening(gate, options, meta.get("backend"), problems)
    if isinstance(report, Outcome):
        if "backend" in meta:
            return report
        return _faults_without_backend(gate, path, report, meta, problems, options)
    report.waive(drt_waiver(version_word(meta.get("drt_version")), meta.get("backend", BACKEND), options))
    loaded = load_driver_evidence(gate, path, meta, problems, options)
    report.add("evidence", loaded.problems)
    report.add("launches", check_launches(gate, loaded) if loaded.cases or loaded.journal else None)
    ran = any(record.ran for record in loaded.cases)
    more = extras(meta, loaded) if extras is not None and not problems else {}
    if "elf_hash" in gate.items:
        hashed = check_elf_hash(loaded) if loaded.cases else None
        extra_hash = more.get("elf_hash_extra") or []
        report.add("elf_hash", [*(hashed or []), *extra_hash] if extra_hash else hashed)
    inputs = check_inputs(gate, loaded) if ran else None
    if inputs is not None:
        inputs = [*inputs, *(more.get("inputs_extra") or [])]
    report.add("inputs", inputs)
    report.add("outputs", None if not ran or inputs else check_outputs(gate, loaded))
    if "device_layer" in gate.items:
        report.add("device_layer", None if problems else check_device_layer(meta))
    for item in gate.items:  # 关口另有的检查项
        if item not in STANDARD_ITEMS:
            report.add(item, more.get(item))
    report.lines += case_lines(gate, loaded) + loaded.lines
    report.lines.append(
        f"  DeviceRT 版本字：{drt_reading(meta.get('drt_version'))}（读到哪个就记哪个，不只看在不在已知集）"
    )
    report.lines.append(allow_pending_line(meta.get("allow_pending"), loaded.journal))
    total = sum(record.after - record.before for record in loaded.cases)
    judged = sum(case.judged for case in gate.cases)
    hashes = "，elf_hash 对上" if "elf_hash" in gate.items else ""
    readings = (
        f"status={meta.get('status')} drt={meta.get('drt_version')} allow_pending={meta.get('allow_pending')}"
    )
    report.summary = f"{judged} 个判分的 case 都逐位相同；发射计数共 {total}{hashes}；{readings}"
    return report.finish()


def allow_pending_line(device_level: str | None, journal: Sequence[Launch]) -> str:
    """报告里的一行：设备级的放行开关（驱动读设备层 info() 记在 meta.txt 里的）与发射日志逐次写的值各是什么。

    这条链上没有任何构造上过板，窗口里的发射都要放行 pending 的构造：开关开着这件事要进窗口记录，判卷把它
    写进报告，窗口记录照抄。
    """
    counts: dict[str, int] = {}
    for launch in journal:
        key = launch.allow_pending or "读不出"
        counts[key] = counts.get(key, 0) + 1
    each = (
        "、".join(f"{key} × {counts[key]}" for key in ("yes", "no", "读不出") if key in counts) or "没有发射"
    )
    return (
        f"  allow_pending：设备级 {device_level or '读不出'}（meta.txt，驱动读设备层的 info() 记的）；"
        f"发射日志逐次写的：{each}"
    )


def driver_gate(
    name: str,
    cases: tuple[Case, ...],
    allow_pending: tuple[str, ...] = ("yes",),
    items: tuple[str, ...] = ITEMS_KERNEL,
) -> Gate:
    """驱动证据一类的关口：判卷用上面的通用判卷，检查项缺省是 ITEMS_KERNEL。"""
    return Gate(name, items, judge_driver_gate, cases, allow_pending)
