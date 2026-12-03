# 交付报告：工单补全预填流的紧凑 KV 传输（kvcompact-1）与版本协商

日期：2026-12-03　分支：`main`（工作区交付，未提交 commit——按约定仅在用户要求时提交）

本轮工单要求：原预填 NDJSON 流**每批都发 logits、末位 logits 重复发送**，传输量过大；
需要新增**逐批无损传 KV 的紧凑格式**、整条流只发**一份**提示词末位 logits、保持
float64 原精度；两端更新后默认启用；同一请求完整交接时新格式响应体必须小于原 NDJSON，
调用方可指定原格式对照；任一端旧版则直接用原 NDJSON；每次补全最多一次远端预填；
网络拆/合包时每批收齐即采用；超时/断流沿用已收连续批次并从首个缺位补算；末批收齐
即使结束帧丢失也能直接续写；续文与同模型单进程贪心一致；`/complete` 返回实际格式与
已读到的原始响应体字节数（半批计入）；用 Docker Compose 起两端并附传输量对比与断流
API 请求；完工前核对改动并自测关键场景。以下逐条交代。

---

## 1. 需求 → 实现 → 验证对照

| 工单要求 | 实现 | 实测/测试 |
|---|---|---|
| 紧凑格式逐批**无损**传 KV，保留原数值精度 | 新增 `app/wire.py` 的 `kvcompact-1` 二进制帧：28B 小端头 + 每数组自描述（ndim/shape/dtype=float64LE）+ **原始 float64 C 序字节**；无 base64、无 cast、无压缩 | `test_binary_array_roundtrip_is_bit_exact`、`test_batch_frame_roundtrip_with_single_final_logits` 断言 `tobytes()` 全等；真实 HTTP 6 场景续文与参考逐 token 相等（任何数值扰动都会改变贪心 id） |
| 整条流只发**一份**提示词末位 logits | compact 流中每批只有 KV；唯一 logits 以 `FLAG_FINAL_LOGITS` 挂在**最后一个批次帧**；`done` 仅元数据、不含 logits | `test_compact_body_smaller_than_ndjson_and_single_logits` 解析 21 个批帧，断言恰有 1 个带 logits 标志且 seq=20；线上 `compare_wire_bytes.py` 抓包一致 |
| 两端都更新后**默认启用** | `CompleteRequest.prefill_format` 默认 `auto`；编排器把 `auto/compact` 映射为内部提议 `wire_format:"compact"`；新预填端按请求返回 compact | 全新栈 `POST /complete`（不带格式字段）响应 `prefill_format="compact"`；`test_default_format_is_compact_with_byte_counts`；demo `[normal]` 实测 compact |
| 同一请求完整交接，新格式响应体**小于**原 NDJSON；可指定原格式对照 | 请求字段 `prefill_format:"compact"\|"ndjson"`（别名 `wire_format`/`format`，`before` 校验器归一）；`examples/requests/compare_{compact,ndjson}.json` + `curl_compare_transport.sh` + `examples/compare_transport.py` + `scripts/compare_wire_bytes.py` | 163 token/bs=8：**compact 339,686 B vs NDJSON 568,514 B，−228,828 B / −40.3%**（ratio 0.597）；测试硬断言 `compact<ndjson 且 ratio<0.75`；两种格式续文互等且等于参考 |
| 任一端是旧版 → 直接用原 NDJSON | 同一条 POST 内带 compact 提议；新预填支持双协议；旧预填忽略未知字段（Pydantic 默认 ignore extra）照旧回 NDJSON；客户端按 `Content-Type`+magic 判定实际协议，**不重发**；旧解码端不带 `wire_format` 时新预填默认 `ndjson` | 真实 HTTP 混合栈：新解码(:8003)+`scripts/legacy_prefill_stub.py` 旧端(:8002)，默认 auto 与显式 compact 提议均得到 `prefill_format="ndjson"`（568,514/568,646 B），续文与新+新 compact 全等；反向：旧载荷（无 wire_format）打新预填 :8001 返回 `application/x-ndjson` 且含每批 tail_logits+done logits；`test_old_ndjson_peer_used_directly_with_one_request` |
| 每次补全最多发起一次远端预填 | `run_completion` 只创建/打开一个 `HttpPrefillStream`；协商在同一请求的响应上完成，无能力探测重试、无格式回退重连；api 层无额外预填调用 | MockTransport 旧端用例断言 `len(requests_seen)==1`；线上最终一轮 17 次 `/complete` 对应 17 次 `/prefill/stream`（访问日志 1:1）；`ScriptedStream.open_count==1` 单测 |
| 网络拆包/合包，每批收齐**立即采用** | `HttpPrefillStream` 改为原始字节缓冲读取；`try_parse_frame` 帧不完整返回 None 且不消费；解析出整帧即返回归一化信封，编排器当场 `PrefixSink.accept_batch`；NDJSON 同样走字节缓冲按 `\n` 切分（容忍无尾换行） | `test_parser_handles_one_byte_splits_and_merged_frames`（逐字节喂入 + 三帧合并解析）；`test_compact_chunked_stream_full_handoff...` 用块长模式 `[1,7,13,64,3,256,1]`（拆+合）走完整 `run_completion`，成功且 `bytes_read==整 body 长度` |
| 超时/断流沿用已收连续批次，从首个缺位补算 | 原状态机保留并扩展到 compact 信封；截止时间作用于每次取帧；超时/EOF/帧错误 → `aclose()` + `sink.takeover()`，按同网格补算 `tokens[k:]` | 真实 HTTP：延迟末段 47 token/上限 600ms → `takeover_timeout` 40 复用/7 补算/5 批，611ms 返回（未等 1500ms 末批）；断流 47 token 发 4 批 → `takeover_disconnect` 32/15；pytest 三场景断言与参考逐 token 相等；compact 超时单测 k=24/补 16 |
| 末批收齐即使结束帧丢失也能直接续写 | compact 唯一 logits 就在末批帧内（帧完整才采用）；NDJSON 末批 tail_logits 同理；EOF 无 done 时全前缀 + 末批 logits → 复用=T、补算=0 | 新故障钩子 `drop_done_after_last`（两端协议均支持）；HTTP 参数化测试 compact/ndjson 均 40→40/0；线上 `curl_last_batch_lost.sh`（47 token）实测 `takeover_disconnect` 47/47、0 补算、6/6 批、21ms，续文 MATCH |
| 续文与同模型单进程贪心一致 | 双协议 KV 均为同一 `prefill_chunk` 内核产物；补算对齐批次网格；续写共用 `greedy_decode`；权重 npz 固定共享 | **70 pytest 全过**；demo 6 场景全部 `MATCH ✅`；`examples/compare_transport.py` 双格式均等于进程内参考；独立 CLI 进程 `reference_greedy.py` 的 24 个 id 与线上 compact API 响应**完全相等**（sha `5bea10fbc7a3b73b`） |
| `/complete` 返回实际格式 + 已读原始响应体字节数，半批计入 | 响应新增 `prefill_format`（实际 `compact`/`ndjson`）与 `prefill_bytes_read`（累计 `aiter_bytes` 块长，客户端设 `Accept-Encoding: identity`）；另附同值别名 `wire_format/bytes_read/raw_response_bytes/prefill_response_bytes` | 正常 compact 339,685 B、强制 ndjson 568,514 B；延迟场景在超时点已读 82,345 B（仅 5 个无 logits 的 KV 帧）；断流 65,876 B；末批丢帧 100,692 B；`test_half_batch_bytes_counted_and_prefix_takeover` 构造“完整帧0+40B 残帧”，断言计数器==截断长度且残帧后正确接手 |
| Docker Compose 起两端 + 对比/断流 API 请求 | `docker-compose.yml` 保持 prefill:8001 + decode:8000 同镜像、健康检查与 `depends_on: service_healthy`；Dockerfile `COPY app` 自动包含新 `wire.py`（无新依赖，仅 stdlib+numpy）；新增 2 个 curl 脚本 + 3 份请求 JSON + 2 个 Python 工具 | Compose YAML 经 PyYAML 解析与结构断言通过；全部 uvicorn 启动命令与本机双进程实测一致；**本沙箱无 docker 二进制/守护进程/ sudo，未实际 `compose up`**（见第 4 节） |
| 完工前核对改动并自测 | 全量 `pytest`、`compileall`、真实双进程 + 混合版本栈、curl 脚本、demo、CLI 交叉验证、日志扫描 | 见第 2、3 节；日志 0 traceback / 0 个 5xx，故障钩子日志符合预期 |

---

## 2. 做成了什么（本轮改动清单）

**新增文件**

- `app/wire.py` — `kvcompact-1` 紧凑二进制线协议：帧头/帧类型/标志、
  自描述 float64 数组编解码、批帧（末批可带唯一 final logits）、done/error
  控制帧、流式 `try_parse_frame`/`parse_batch_payload`、格式别名归一
  （`auto/compact/compact-v1/kvcompact-1/binary` ↔ `ndjson/json/legacy/v1` 等）、
  帧长上限与协议错误类型。
- `tests/test_wire_protocol.py` — 9 个测试（码糕 bit-exact、拆包/合包、坏帧、
  真实 163 请求体积与单 logits 断言、MockTransport 对抗分块全交接/半批计数/
  旧端回退/强制 NDJSON）。
- `examples/compare_transport.py` — 对同一请求分别以 compact/ndjson 调
  `/complete`，打印实际格式与字节数、断言 compact 更小、两格式与单进程参考
  逐 token 一致；附带默认 auto 探测。
- `examples/curl_compare_transport.sh` — 两个对比请求的 curl + 内嵌 Python
  汇总，compact 不小于 NDJSON 时 exit 1。
- `examples/curl_last_batch_lost.sh` — 末批收齐/结束帧丢失场景的 curl。
- `scripts/compare_wire_bytes.py` — 直连预填端测量两种协议原始 body 字节。
- `scripts/legacy_prefill_stub.py` — 旧版 NDJSON-only 预填模拟器（忽略
  `wire_format`），用于真实 HTTP 混合版本联调与文档化复现。
- `examples/requests/compare_compact.json`、`compare_ndjson.json`、
  `disconnect_last_batch.json`（由 `examples/make_requests.py` 重新生成，
  并已实际运行生成）。

**修改文件**

- `app/prefill_server.py` — 同一 `POST /prefill/stream` 双协议分支；抽出
  共享 `_iter_batches`（统一分块计算与延迟/断流钩子，断流用内部
  `_SimulatedStreamDrop` 信号确保不补发 done）；compact 生成器逐帧产出、
  末批挂唯一 logits、metadata-only done、二进制 error 帧；NDJSON 路径保持
  原字节级行为并支持 `drop_done_after_last`；`/healthz` 与 `/` 上报
  `wire_protocols`/版本 1.1.0。
- `app/prefill_client.py` — 重写为原始字节缓冲的双协议客户端：内容类型 +
  magic 判定、`_fill` 逐块计数、compact 帧解析与 NDJSON 行解析共用缓冲、
  残帧报错、`wire_format`/`bytes_read` 遥测、`aclose` 幂等。
- `app/orchestrator.py` — `CompletionParams` 增 `prefill_format`/
  `drop_done_after_last`；payload 增 `wire_format` 提议与新钩子；
  `PrefixSink.accept_batch` 统一接受 NDJSON 信封与 compact 归一化数组；
  logits 来源统一（NDJSON done / 各批 tail / compact 末批唯一副本）；
  收尾读取流的实际格式与字节数写入 `CompletionResult`；响应字典新增
  `prefill_format`、`prefill_bytes_read` 及四个别名键。
- `app/schemas.py` — `CompleteRequest.prefill_format`（默认 auto，
  `before` 校验器接受 `wire_format`/`format` 别名，非法值 422，值归一）；
  `PrefillOptions.drop_done_after_last`；`PrefillStreamRequest.wire_format`
  （默认 ndjson，保证旧解码端兼容）与 `drop_done_after_last`；
  `CompleteResponse` 新增实际格式、字节计数与别名字段。
- `app/api_server.py` — 透传新参数；预填 httpx 客户端加
  `Accept-Encoding: identity`（字节计数=线上 body  octets）；healthz
  上报 `prefill_formats`/默认格式/版本。
- `examples/demo_client.py` — 场景从 3 扩到 6（新增双格式对比与末批丢帧），
  打印实际格式与字节数，结尾按场景数汇总。
- `examples/make_requests.py` — 生成三份新请求文件。
- `tests/conftest.py` 无需改动（既有真实双 uvicorn 栈自动覆盖新默认 compact）；
  `tests/test_orchestrator_units.py` 的 `ScriptedStream` 增
  `wire_format/bytes_read/open_count` 遥测，新增 3 个 compact 状态机测试；
  `tests/test_api_integration.py` 新增 6 个测试项（默认 compact+遥测、别名
  HTTP+422、双格式体积/一致性、末批丢帧参数化×2、默认断连走 compact）。
- `README.md` 全面更新协议/字段/示例/测试说明；`.gitignore` 增加 `.pylibs/`；
  新脚本加可执行位。

**未改动但关键的既有资产**：`app/model.py`（内核与权重不变）、
`app/kv_codec.py`（NDJSON 基线原样保留）、`Dockerfile`、`docker-compose.yml`、
固定权重 `app/weights/model_weights.npz`（sha256 前缀 `5bea10fbc7a3b73b`）。
运行时依赖零新增（紧凑帧只用标准库 `struct/json` + 已有的 numpy）。

---

## 3. 实测结果（本沙箱真实执行）

环境：Debian 12 (bookworm)、Python 3.11.2；无 Docker/守护进程/sudo；
系统 Python 无 pip/ensurepip。用仓库 `.bootstrap/get-pip.py` 思路改为从 PyPI
下载 pip wheel 引导，将 `requirements.txt` 固定版本 + pytest 8.3.4 + PyYAML
6.0.2 以 `pip install --target /workspace/.pylibs` 安装（numpy 2.2.6、
fastapi 0.115.6、uvicorn 0.34.0、httpx 0.28.1、pydantic 2.14.4），
数值线程固定 1。另建 `.venv/bin/python`  shim（仅本机测试用、已 gitignore）
让 `scripts/run_local_stack.sh` 原样运行。

### 3.1 自动化测试

```
PYTHONPATH=.pylibs:. OMP/OPENBLAS/MKL_NUM_THREADS=1 \
  python3 -m pytest tests -v
=> 70 passed, 2 warnings in ~4.8s
```

分布：`test_model_kernel.py` 38（含 8 长度×4 batch=32 组分块 vs 一次性全前向
贪心等价、163 token 工单、bit-exact codec 等）、`test_api_integration.py` 13
（真实双 uvicorn + HTTP）、`test_orchestrator_units.py` 10、
`test_wire_protocol.py` 9。2 个 warning 均为既有的 websockets 旧 API 弃用提示，
与本次改动无关；中途出现过的 Pydantic `validation_alias` 警告已通过改用
`model_validator(before)` 别名方案消除（最终日志 0 条）。

### 3.2 传输量对比（核心指标，163 token 工单提示，batch_size=8，21 批）

| 测量方式 | compact kvcompact-1 | 原 NDJSON | 降幅 |
|---|---|---|---|
| 测试内用真实内核构造 body（无 request_id 元数据差异） | 339,644 B | 567,658 B | **40.2%**（ratio 0.598） |
| 直连预填 `scripts/compare_wire_bytes.py`（真实 HTTP） | 339,683 B | 568,447 B | **40.2%** |
| 经 `/complete` 的 `prefill_bytes_read`（`compare_*.json`） | **339,686 B** | **568,514 B** | **−228,828 B / 40.3%** |

节省来源：去掉 base64 的 +33% 膨胀（KV 原始 333,824 B/163 token）、删除
21 批每批 490 维 logits（旧协议约 110 KB base64）与 done 重复 logits
（约 5.2 KB）、用紧凑二进制描述替代逐数组 JSON 键/shape 包装。compact 全流
仅 1 份 logits（末批帧）。

### 3.3 本机双进程端到端（`scripts/run_local_stack.sh`，:8001 预填 / :8000 解码，最终代码重启后）

五个交付 curl 脚本全部 exit 0；响应关键字段（直接从响应 JSON 提取）：

| 脚本/场景 | status | 实际格式 | 已读字节 | 复用/补算 | 批次 | total | 与单进程贪心 |
|---|---|---|---|---|---|---|---|
| `curl_normal.sh`（163 token，24 步） | handoff_complete | compact | 339,685 | 163/0 | 21/21 | 40 ms | 与 CLI/参考逐 token 相等 |
| `curl_compare_transport.sh`（compact 请求） | handoff_complete | compact | 339,686 | 163/0 | 21/21 | — | 两格式续文互等 ✅ |
| `curl_compare_transport.sh`（ndjson 请求） | handoff_complete | ndjson | 568,514 | 163/0 | 21/21 | — | ✅ |
| `curl_delayed_tail.sh`（47 token，间隔100ms+末批延迟1500ms，上限600ms） | takeover_timeout | compact | 82,345（超时点已读，仅前 5 个 KV 帧） | 40/7 | 5/6 | 611 ms（<1500ms） | MATCH ✅ |
| `curl_disconnect.sh`（47 token，发 4 批断流） | takeover_disconnect | compact | 65,876 | 32/15 | 4/6 | 29 ms | MATCH ✅ |
| `curl_last_batch_lost.sh`（47 token，`drop_done_after_last`） | takeover_disconnect | compact | 100,692 | **47/0** | 6/6 | 21 ms | MATCH ✅ |

- `examples/demo_client.py`（6 场景）：`DEMO RESULT: all 6 scenarios ...
  exactly matching single-process greedy generation`，6/6 `CONSISTENCY: MATCH ✅`。
- `examples/compare_transport.py`：exit 0，输出
  `compact is SMALLER by 228828 bytes (40.3% reduction, ratio 0.597)` 与
  `both formats match single-process greedy MATCH ✅`。
- 独立 CLI 交叉验证：`scripts/reference_greedy.py --text
  "$(cat examples/workorder_prompt.txt)" --steps 24 --batch-size 8 --json`
  输出的 24 个 id `[388,361,482,402,383,355,126,376,453,297,47,355,364,283,
  439,482,402,232,122,485,107,376,166,116]` 与线上 compact `/complete` 响应
  `continuation_token_ids` **完全相等**。
- 服务日志扫描：主栈 `stack.log` 无 Traceback/ERROR、`500` 计数 0；
  预期故障日志 `simulated disconnect after 4 batches` ×2、
  `compact all 6 batches emitted; dropping terminal done` ×2（curl 与 demo
  各一轮）；访问日志中 `/complete` 17 次与 `/prefill/stream` 17 次一一对应。

### 3.4 混合版本（真实 HTTP，非 Mock）

- 启动 `scripts/legacy_prefill_stub.py`（:8002，仅 NDJSON，health 上报
  `wire_protocols=["ndjson-v1"]`）与一个指向它的新版解码（:8003）。
- 对 :8003 POST `normal.json`（默认 auto，请求体含 compact 提议）：
  响应 `prefill_format="ndjson"`、`prefill_bytes_read=568,514`、
  `handoff_complete`，续文与 :8000 新+新 compact 的响应**逐 token 相同**。
- 显式 `"prefill_format":"compact"` 打同一旧端：仍 `ndjson`（568,646 B，
  request_id 长度不同），续文相同——证明“任一端旧版直接用原 NDJSON”且
  协商不产生第二次预填。
- 反向兼容：用**旧契约载荷**（无 `wire_format`）直接 POST 新预填 :8001：
  返回 `application/x-ndjson; charset=utf-8`，首帧为 `batch` 且带
  `tail_logits`/2 层，末帧 `done` 带 `last_logits`；带 `wire_format:"compact"`
  则返回 `application/x-kv-compact` 且首 4 字节为 `KVC1`。
- 自动化层另有 `httpx.MockTransport` 用例精确断言旧端场景只收到 1 个请求。

### 3.5 Docker 交付物静态核对

- `docker-compose.yml` 经 PyYAML 解析：服务 `prefill`/`decode`，同一
  `image: workorder-prefill:latest` 与 build context `.`；prefill 命令
  `uvicorn app.prefill_server:app --host 0.0.0.0 --port 8001`，decode 为
  `app.api_server:app` :8000；端口仅绑 `127.0.0.1`；decode
  `depends_on: prefill: service_healthy`；两端均有 urllib 健康检查与
  单线程 BLAS 环境变量；decode 设 `PREFILL_BASE_URL=http://prefill:8001`。
- `Dockerfile` 基于 `python:3.11-slim`，先装 `requirements.txt`（本轮零新增
  依赖），`COPY app /app/app` 会包含新 `app/wire.py` 与权重；设
  `PYTHONPATH=/app` 与单线程数值环境。
- 全部 Python 文件 `compileall` 通过；容器内执行的 uvicorn 命令与本沙箱
  已实测的本机双进程命令仅差主机名/端口（代码经 `PREFILL_BASE_URL` 适配）。

---

## 4. 未完成项 / 已知限制（如实说明）

1. **本沙箱没有 Docker**（无 `docker`/`docker compose` 二进制、无
   `/var/run/docker.sock`、无 sudo），因此**未实际执行
   `docker compose up --build`**。Compose/Dockerfile 已通过 YAML/结构/
   构建上下文静态核对，且镜像内运行的两条 uvicorn 命令已在本机以两个独立
   进程（含一个指向旧协议桩的第三解码进程）真实跑通；在有 Docker 的环境
   执行 `docker compose up --build -d && bash examples/curl_compare_transport.sh`
   即可复现全部数字。若构建期无法访问 PyPI，需配置内网 pip 镜像。
2. **模型仍是未训练的固定随机权重玩具模型**（种子 41）：续文是确定性随机
   字符流（已选种子避免单 token 死循环，但语义无意义、有局部重复）。本轮
   验证的是传输压缩、协议兼容、交接/补算状态机与数值一致性，不是工单语言
   质量；替换真实模型时保持 `kvcompact-1` 帧与 `orchestrator` 状态机即可。
3. **延迟末段示例的具体批次落点随机器负载波动**：本次最终栈稳定得到
   “前 5 批 40 token 到达、上限 600ms 触发、末 7 token 补算、611ms 返回”；
   pytest 中用更保守的 40-token/120ms/1500ms/700ms 参数断言了确定计数
   （32/8）。任何环境下响应的 `reused/recomputed` 都是实际值且和恒等于
   prompt 长度，`prefill_bytes_read` 也是实际读取字节。
4. 服务仍为单 worker、无鉴权/TLS/持久化（预填请求间无状态，KV 仅在单次
   请求生命周期内）；未做压测/多副本/带宽基准，本轮只测了响应体字节数与
   功能时延（正常交接决策约 31–71ms）。
5. compact 帧数组以**小端 float64** 承载（dtype code 1，解码用 `<f8`）；
   目标镜像 `python:3.11-slim` 为 linux x86_64（小端），与实测环境一致；
   若未来跨大端架构部署需在 codec 增加字节序处理。帧本身自描述 shape/dtype，
   但协议版本目前只有 `kvcompact-1`。
6. 未执行 git commit（用户未要求）；所有改动在工作区。`.venv/`、`.pylibs/`、
   `.bootstrap/`、`__pycache__/`、`.pytest_cache/`、`*.log` 均已被
   `.gitignore` 忽略；自测日志留在 `/workspace/*.log`（gitignored），
   关键数字已固化在本报告与 README。

## 5. 复现实验命令

```bash
cd /workspace

# 方式 A：Docker（交付形态；本沙箱无 Docker，未在此执行）
docker compose up --build -d
bash examples/curl_compare_transport.sh
bash examples/curl_normal.sh
bash examples/curl_delayed_tail.sh
bash examples/curl_disconnect.sh
bash examples/curl_last_batch_lost.sh

# 方式 B：本机双进程（本报告全部数字的实测方式）
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt pytest pyyaml
bash scripts/run_local_stack.sh &
.venv/bin/python -m pytest tests -q                      # 70 passed
.venv/bin/python examples/compare_transport.py           # compact vs NDJSON
.venv/bin/python examples/demo_client.py                 # 6 场景 MATCH
PREFILL_BASE_URL=http://127.0.0.1:8001 \
  .venv/bin/python scripts/compare_wire_bytes.py         # 协议级字节
.venv/bin/python scripts/reference_greedy.py \
  --text "$(cat examples/workorder_prompt.txt)" --steps 24 --batch-size 8 --json

# 混合版本（旧端回退）
.venv/bin/python scripts/legacy_prefill_stub.py --port 8002 &
PREFILL_BASE_URL=http://127.0.0.1:8002 \
  .venv/bin/python -m uvicorn app.api_server:app --host 127.0.0.1 --port 8003
curl -sS -X POST http://127.0.0.1:8003/complete -H 'Content-Type: application/json' \
  --data @examples/requests/normal.json | jq '{prefill_format,prefill_bytes_read}'
```
