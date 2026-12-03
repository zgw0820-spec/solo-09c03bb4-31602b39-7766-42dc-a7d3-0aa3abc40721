# 工单补全 · 预填交接系统（FastAPI + 固定权重 NumPy 因果注意力）

长工单提示词交给**独立预填进程**分批计算并流式交付 KV；解码进程收齐完整状态后用
同一固定权重的小型因果注意力模型做贪心续写。等待预填超过上限、传输断开、或末批
收齐但结束帧丢失时，解码进程沿用已收到的**连续前缀 KV**，从**首个缺位**补算提示词，
再继续贪心生成；接手后迟到的预填结果一律不得改动当前上下文。接口如实返回**实际使用
的传输格式**与**已读到的原始响应体字节数**（半批也计入），且续文与同模型单进程
贪心生成**逐 token 一致**。

本轮在原有 NDJSON 协议之外新增**紧凑二进制协议 `kvcompact-1`**：逐批以长度前缀
二进制帧**无损**传输原始 float64 KV（去掉 base64 膨胀与逐数组 JSON 包装），整条流
**只发送一份**提示词末位 logits（挂在最后一个批次帧上）。两端均为新版时 `/complete`
**默认启用 compact**；任一端是旧版则在同一次请求内按响应自动回退原 NDJSON（每次
补全最多发起一次远端预填）。调用方也可用 `prefill_format:"ndjson"` 强制原格式做
传输量对照。实测 163 token 工单、batch_size=8 的完整交接：compact 响应体
**339,686 字节** vs 原 NDJSON **568,514 字节，减少 40.3%**，续文逐 token 相同。

## 架构

```
                         Docker Compose  两个端（同一镜像，两个命令）
 ┌───────────────────────────────┐        ┌───────────────────────────────┐
 │  decode 端  (FastAPI :8000)   │        │  prefill 端 (FastAPI :8001)   │
 │  POST /complete                │  一次   │  POST /prefill/stream          │
 │  - 校验 tokens/步数/等待上限   │ ─────► │  - 加载固定 weights.npz        │
 │  - 格式协商(auto→compact/NDJSON)│ POST   │  - 按 batch_size 分块 prefill │
 │  - 字节缓冲帧解码(拆包/合包)   │        │  - compact: 二进制 KV 帧      │
 │  - 汇聚连续前缀 KV (PrefixSink)│ ◄───── │    + 末批携带唯一末位 logits  │
 │  - 超时/断连/丢结束帧 → 接手   │ 帧/NDJSON│  - ndjson: 原 base64 协议     │
 │  - 共享 greedy_decode 续写      │  流     │  - 故障钩子: 延迟/断流/丢done │
 │  - 返回实际格式 + 已读字节数   │        │                                │
 └───────────────┬───────────────┘        └───────────────────────────────┘
                 │ 响应 JSON: prefill_format / prefill_bytes_read /
                 │ status / reused / recomputed / continuation_token_ids / text
                 ▼
        调用方（curl / examples/demo_client.py / compare_transport.py）
```

关键实现点：

- `app/model.py`：纯 NumPy float64、2 层 / 4 头 / d=64 / MLP=128、词表 490、
   tied LM head 的因果注意力模型。所有路径（预填分块、接手补算、每个解码步、
  单进程参考）都调用同一个 `CausalLM.prefill_chunk` 内核；KV 缓存按绝对位置
  预分配。
- **两种线协议**：
  - `app/kv_codec.py`：原 NDJSON 协议——KV/logits 为原始 float64 字节的 base64
    JSON 信封，**无损、无 cast**；每批带本批末位 logits，`done` 再带一份全序列
    末位 logits（基线对照，旧端兼容）。
  - `app/wire.py`：新 `kvcompact-1` 紧凑二进制协议——28 字节小端头
    （magic `KVC1`/版本/帧类型/标志/seq/start/end/payload 长度）+ 自描述
    数组描述符 + 原始 float64 C 序字节；帧类型 `batch/done/error`，末批帧以
    `FLAG_FINAL_LOGITS` 附带**唯一一份**提示词末位 logits；`done` 仅含元数据。
    `try_parse_frame` 只在整帧收齐时返回，天然正确处理 TCP 拆包/合包。
- `app/prefill_client.py`：单条流式 POST，按响应 `Content-Type`/首字节 magic
  判定实际协议；同一只读字节缓冲同时服务二进制帧与 NDJSON 行；逐块累计
  `bytes_read`（超时/断流时已缓冲的半批字节也计入）；`next_envelope()` 每解析
  出一个完整批次即返回，编排器随即采用。
- `app/orchestrator.py`：状态机 + `PrefixSink`。批次仅在 `start == cache.length`
  （连续）且会话处于 `streaming` 阶段时入缓存（compact 帧与 NDJSON 信封统一
  处理）；超时/EOF/错误即关闭上游流并把 sink 置为 `takeover`，此后迟到批次一律
  计数忽略。全部批次到齐但结束帧丢失时，直接用末批携带的末位 logits 续写
  （复用=T，补算=0）；否则按同一 `batch_size` 网格对 `tokens[k:]` 补算。
- **版本协商只有一次请求**：新解码端在请求体带 `wire_format:"compact"` 表示
  提议；新预填端返回 compact；旧预填端忽略未知字段、照旧返回 NDJSON，客户端按
  实际响应解码并在 `/complete` 回传真实格式。旧解码端不带该字段，新预填端默认
  `ndjson`。任何回退都不重发请求。

## 目录

```
app/
  model.py             # 固定权重 NumPy 因果模型、KV 缓存、贪心解码
  tokenizer.py         # 固定字符词表（490），text 便捷入参
  kv_codec.py          # 原 NDJSON: ndarray <-> base64 帧（bit-exact）
  wire.py              # 新 compact kvcompact-1 二进制帧编解码 + 格式归一
  schemas.py           # /complete 与 /prefill/stream 的 pydantic 契约
  prefill_server.py    # 预填端 FastAPI：双协议流式 KV + 故障钩子
  prefill_client.py    # 解码端流式客户端：缓冲帧解析/拆合包/字节计数/协商
  orchestrator.py      # 交接/超时/断连/丢帧状态机与计数
  api_server.py        # 解码端 FastAPI：POST /complete
  config.py            # 路径、PREFILL_BASE_URL、边界
  weights/model_weights.npz   # 提交的固定权重（种子 41，163,968 参数）
scripts/
  build_weights.py           # 由固定种子重新生成 weights.npz
  reference_greedy.py        # 同模型单进程贪心参考（CLI，一致性 oracle）
  run_local_stack.sh         # 无 Docker 时以两个本机 uvicorn 进程启动两端
  compare_wire_bytes.py      # 直连预填端测量两种协议原始响应体字节数
  legacy_prefill_stub.py     # 旧版 NDJSON-only 预填模拟器（混合版本联调）
examples/
  requests/*.json            # 已嵌入 token 序列的示例请求（含 compare_*）
  curl_normal.sh             # 示例 1：正常交接（默认 compact）
  curl_compare_transport.sh  # 示例 2：同一请求 compact vs NDJSON 传输量对比
  curl_delayed_tail.sh       # 示例 3：延迟末段 → 超时接手
  curl_disconnect.sh         # 示例 4：发 4/6 批后断流 → 断连接手
  curl_last_batch_lost.sh    # 示例 5：末批收齐、结束帧丢失 → 直接续写
  compare_transport.py       # /complete 双格式对比 + 参考逐 token 校验
  demo_client.py             # 6 场景端到端演示 + 单进程参考比对
  make_requests.py           # 重新生成 examples/requests
tests/                       # 70 个测试（内核/编排/紧凑线协议/真实双 HTTP 集成）
Dockerfile                   # 同一镜像，compose 用不同 command 起两端
docker-compose.yml           # prefill + decode 两端，健康检查与依赖
requirements.txt
DELIVERY.md                  # 交付报告：做成了什么、实测结果、未完成项
```

## 快速开始（Docker Compose，推荐）

需要 Docker Engine + Compose v2。

```bash
cd /workspace
docker compose up --build -d
docker compose ps                      # 两端均应为 healthy
curl -sS http://127.0.0.1:8000/healthz | python3 -m json.tool
curl -sS http://127.0.0.1:8001/healthz | python3 -m json.tool  # 含 wire_protocols
```

运行 API 示例（全部脚本均在本机双进程栈实测 exit 0）：

```bash
bash examples/curl_normal.sh              # 正常交接：163/163 复用，默认 compact
bash examples/curl_compare_transport.sh   # 传输量对比：compact 比 NDJSON 小 ~40%
bash examples/curl_delayed_tail.sh         # 延迟末段：超时接手，40 复用 / 7 补算
bash examples/curl_disconnect.sh         # 传输断开：32 复用 / 15 补算
bash examples/curl_last_batch_lost.sh     # 末批收齐/结束帧丢失：47 复用 / 0 补算
```

或运行带自动一致性校验的客户端（宿主任意 Python 3.11 环境安装
`httpx numpy`，或使用仓库 `.venv`）：

```bash
.venv/bin/python examples/demo_client.py          # 6 场景，全部 MATCH
.venv/bin/python examples/compare_transport.py    # 双格式字节对比 + 参考校验
# 直连预填端的协议级字节测量：
PREFILL_BASE_URL=http://127.0.0.1:8001 .venv/bin/python scripts/compare_wire_bytes.py
```

停止：`docker compose down`。

### 混合版本（任一端旧版 → 原 NDJSON）

```bash
# 旧版 NDJSON-only 预填模拟器在 :8002
.venv/bin/python scripts/legacy_prefill_stub.py --port 8002
# 新版解码端指向旧端（:8003）
PREFILL_BASE_URL=http://127.0.0.1:8002 \
  .venv/bin/python -m uvicorn app.api_server:app --host 127.0.0.1 --port 8003
# 默认 auto 也会协商到 ndjson；响应 prefill_format="ndjson"，续文与新+新一致
curl -sS -X POST http://127.0.0.1:8003/complete -H 'Content-Type: application/json' \
  --data @examples/requests/normal.json | jq '{prefill_format, prefill_bytes_read}'
```

### 无 Docker 的本机双进程自测

```bash
python3 -m venv .venv   # 若系统缺少 ensurepip，可用 .bootstrap/get-pip.py 引导
.venv/bin/pip install -r requirements.txt pytest pyyaml
bash scripts/run_local_stack.sh        # 预填 :8001，解码 :8000（两个独立进程）
# 另一个终端：
.venv/bin/python examples/demo_client.py
.venv/bin/python -m pytest tests -q
```

## API 契约

### `POST /complete`（解码端，:8000）

请求体：

| 字段 | 类型 | 说明 |
|---|---|---|
| `tokens` | `int[]` | **提示词 token 序列（规范输入）**，id ∈ `[0,490)`，非空 |
| `text` | `string` | 可选；用固定字符分词器编码为 `tokens`（与 `tokens` 二选一） |
| `max_new_tokens` | int, 1..256 | **续写步数**，默认 32 |
| `prefill_wait_ms` | number, 0..60000 | **预填等待上限（毫秒）**，默认 1000 |
| `batch_size` | int, 1..128 | 预填 KV 批次大小，默认 8 |
| `prefill_format` | `"auto"`/`"compact"`/`"ndjson"` | 预填线格式选择，默认 `auto`（新版两端默认 compact；旧端自动回退 NDJSON）。别名 `wire_format`、`format` 同义 |
| `eos_token_id` | int? | 可选停止 id；默认不提前停止，写满步数 |
| `request_id` | string? | 可选，缺省自动生成 |
| `prefill_options` | object? | 演示/故障钩子：`interval_ms`、`tail_delay_ms`、`disconnect_after_batches`、`drop_done_after_last` |

响应（关键字段，新增的线协议遥测）：

```json
{
  "request_id": "example-compare-compact",
  "status": "handoff_complete",
  "prompt_tokens": 163,
  "reused_prompt_tokens": 163,
  "recomputed_prompt_tokens": 0,
  "batches_received": 21,
  "batches_expected": 21,
  "late_batches_ignored": 0,
  "prefill_format": "compact",
  "prefill_bytes_read": 339686,
  "wire_format": "compact",
  "bytes_read": 339686,
  "raw_response_bytes": 339686,
  "continuation_token_ids": [388, 361, 482, "..."],
  "continuation_text": "固螺即保调轴…",
  "model": {"name": "tiny-causal-attn-numpy", "vocab_size": 490, "weights_sha256": "5bea10fbc7a3b73b…"}
}
```

- `prefill_format`：**本次实际使用**的上游预填线格式（`"compact"` 或 `"ndjson"`）。
- `prefill_bytes_read`：解码端从预填响应体**实际读到的原始字节数**（`Accept-Encoding:
  identity`，即线上网线字节）；超时时已读入缓冲的半批帧字节、断流时的残帧字节都
  计入。`wire_format`/`bytes_read`/`raw_response_bytes`/`prefill_response_bytes`
  是同值别名。
- `status`：`handoff_complete`（收齐连续前缀且终态校验通过）、
  `takeover_timeout`（到达等待上限）、`takeover_disconnect`（EOF/HTTP 错误/
  error 信封/结束帧丢失）。
- 计数恒满足 `reused_prompt_tokens + recomputed_prompt_tokens == prompt_tokens`。
  全部批次到齐但 `done` 丢失时，末批携带的末位 logits 可直接续写，此时
  `recomputed_prompt_tokens == 0`（`curl_last_batch_lost.sh` 复现）。

### `POST /prefill/stream`（预填端，:8001，内部协议）

请求：`{request_id, tokens, batch_size, interval_ms, tail_delay_ms,
disconnect_after_batches, drop_done_after_last, wire_format}`，其中
`wire_format` 默认 `"ndjson"`（旧解码端不传即得原协议），新解码端发
`"compact"` 提议。

- `wire_format:"ndjson"` → `Content-Type: application/x-ndjson`，每行一个信封：

```json
{"type":"batch","seq":0,"start":0,"end":8,"layers":[{"layer":0,"k":{"shape":[8,4,16],"dtype":"float64","data":"<base64>"},"v":{…}},…],"tail_logits":{"shape":[490],"dtype":"float64","data":"…"}}
{"type":"done","prompt_len":163,"num_batches":21,"last_logits":{…},"elapsed_ms":12.3}
```

- `wire_format:"compact"` → `Content-Type: application/x-kv-compact`
  （响应头 `X-KV-Wire: kvcompact-1`），连续二进制帧：

```
帧头 28B 小端: magic "KVC1" | version u8=1 | type u8(1batch/2done/3error)
              | flags u16(bit0=末批带 final logits) | seq u32 | start u32
              | end u32 | payload_len u64
batch payload: n_arrays u8 (=2*n_layers) + 每数组[ndim u8 + shape u32*ndim
              + dtype u8(1=float64LE) + 原始 C 序 float64 字节]，
              顺序 k0,v0,k1,v1,…；末批额外追加一个 logits 数组（全流唯一一份）
done payload : 元数据 JSON（prompt_len/num_batches/batch_size/elapsed_ms/request_id）
error payload: {"type":"error","error":"…"} JSON
```

两种格式的 KV/logits 都来自同一 `prefill_chunk` 内核的原始 float64 输出，
compact 仅去掉 base64/JSON 包装并删除重复 logits，**数值逐字节无损**。

## 一致性如何保证

1. 权重文件固定且两端、参考脚本、测试共用同一 `app/weights/model_weights.npz`
   （响应与 CLI 均回传 sha256 前 16 位 `5bea10fbc7a3b73b`）。
2. 预填批次 KV 是 `prefill_chunk` 内核的直接产物；NDJSON 经 base64 bit-exact，
   compact 直接承载原始 float64 字节；解码端把收到的 KV 原样写入同构 `KVCache`
   （测试断言 `tobytes()` 相等）。
3. 正常交接使用末位 logits（NDJSON 的 `done` 或 compact 末批唯一副本）；
   接手补算严格沿用同一 `batch_size` 网格与同一内核；续写循环是共享的
   `greedy_decode`。
4. 自测覆盖：分块（batch 1/4/8/16）与一次性全前向在 8 种 prompt 长度上贪心
   token 完全相同（32 组参数化）；**70 个 pytest 全过**，含 compact 帧
   拆包/合包/半批计数/旧端回退/双格式字节对比、以及两个真实 uvicorn 进程上的
   HTTP 集成（6 个 `/complete` 场景 + 真实双格式对照）；独立 CLI 进程与
   API compact 响应逐 token 相等；demo 6 场景全部 MATCH。

> 说明：该模型是**未训练的固定随机权重玩具模型**，作用是验证分布式预填/交接
> 机制与数值一致性；`continuation_text` 是确定性的随机字符流（偶有重复），
> 不代表真实工单语言质量。接入真实模型时只需替换 `app/model.py` 的权重与
> 内核、保持线协议与编排状态机不变。

## 测试

```bash
.venv/bin/python -m pytest tests -v
# => 70 passed（test_model_kernel 38 / test_api_integration 13 /
#    test_orchestrator_units 10 / test_wire_protocol 9）
```

新增/强化的关键测试：

- `tests/test_wire_protocol.py`：数组/帧 bit-exact 往返；1 字节拆帧与多帧
  合包解析；坏 magic/超长长度拒绝；163 token 真实请求 compact 体严格小于
  NDJSON（断言 ratio<0.75）且全流恰有 1 个带 logits 的末批帧；MockTransport
  下对抗性分块（[1,7,13,64,3,256,1]）完整交接且 `bytes_read==整 body 长度`、
  请求数=1；截断半帧时 `bytes_read==截断长度`、保留 8 token 前缀并补算 32；
  旧 NDJSON 对等端忽略 compact 提议时实际走 NDJSON 且只发一次请求；强制
  NDJSON 的分块读取与计数。
- `tests/test_api_integration.py`：默认即 compact 且遥测字段/别名齐全；
  `format`/`wire_format` 别名 over HTTP 与非法值 422；同一 163 请求双格式
  字节对比（compact<NDJSON、ratio<0.75）且两边续文都等于参考；
  `drop_done_after_last` 在 compact 与 ndjson 下均 40/40 复用、0 补算并
  与参考一致；默认断连场景走 compact 且计数/一致性正确。
- `tests/test_orchestrator_units.py`：compact 归一化信封完整交接、无 done
  EOF 直接续写、compact 超时从首个缺位补算；脚本流携带 `wire_format`/
  `bytes_read`/`open_count` 遥测断言。

重新生成固定权重：`.venv/bin/python scripts/build_weights.py`

## 环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `PREFILL_BASE_URL` | `http://prefill:8001`（容器）/ 本机脚本设为 `http://127.0.0.1:8001` | 解码端访问预填端 |
| `MODEL_WEIGHTS` | `app/weights/model_weights.npz` | 权重文件路径 |
| `OMP/OPENBLAS/MKL_NUM_THREADS` | `1`（Dockerfile/启动脚本已设） | 确定性数值 |
