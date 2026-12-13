# SPEC: labgpu 동작 명세

> 이 문서가 기준입니다. 코드와 이 문서가 다르면 코드가 버그입니다. 동작을 바꿀 때는 이 문서를 먼저
> 고칩니다. 배경과 목표는 [INTENT.md](INTENT.md)를 보세요.

## 0. 구성 요소

| 구성 요소 | 어디서 도나 | 하는 일 |
|---|---|---|
| `cuda_frac` 가속기 플러그인 (`labgpu.accelerator`) | 각 GPU 노드의 Backend.AI **agent** 프로세스 안 | GPU를 `cuda.shares`(소수) 단위로 할당하고, HAMi-core로 컨테이너별 GPU 메모리·SM 사용률을 제한합니다. |
| `gpu_spot_N` 스팟 플러그인 (`labgpu.accelerator.spot_plugin`) | agent 프로세스 안 | GPU 종류별 스팟 슬롯(`cuda-pro6000-spot.shares` 등, 소수 가능)을 빌려줄 수 있는 GPU 수만큼 냅니다(2.12). |
| `labgpu-spot` 감시기 (`labgpu.spot`) | 각 GPU 노드의 agent 프로세스 안 백그라운드 스레드 (root, 2.13) | 소유자가 안 쓰는 GPU를 판정해 현황 파일에 쓰고, 스팟 세션을 옮기거나 멈춰 두거나 내보냅니다(2장). |
| 공용 모듈 (`labgpu.fraction`, `labgpu.nvml`, `labgpu.procmap`, `labgpu.devalloc`) | 둘 다 | 할당량 계산, NVML 조회, PID→컨테이너 매핑. |

두 구성 요소는 **서로 독립적**입니다. 플러그인만 써도(fGPU만), 감시기만 써도(오픈소스 `cuda`
플러그인) 동작해야 합니다.

### 의존성

- Python ≥ 3.12
- `nvidia-ml-py` (NVML 바인딩, `import pynvml`)
- 플러그인: Backend.AI agent(26.8.3 기준, 25.x도 고려)가 이미 설치한 패키지(`ai.backend.agent`, `ai.backend.common`, `aiodocker`)
- 컨트롤러: `docker` CLI, 표준 라이브러리(`sqlite3`, `tomllib`)만
- 호스트에 설치된 HAMi-core `libvgpu.so` (vendoring하지 않음, 직접 빌드해 둠)

---

## 1. `cuda_frac` 가속기 플러그인

### 1.1 등록

- 엔트리 포인트 그룹 `backendai_accelerator_v21`에 두 종류를 등록합니다.
  - **`cuda_frac`** → `CUDAFracPlugin`. `key` 기본값 **`cuda`**. 노드의 GPU가 모두 같은 종류일 때 씁니다.
    WebUI가 `cuda.shares`를 fGPU로 인식합니다.
  - **`gpu_slot_1` ~ `gpu_slot_4`** → `GpuSlotPlugin1~4`. GPU 종류별 슬롯용입니다(1.11). (`GpuSlotPlugin5`, `SpotSlotPlugin5` 클래스는
    코드에 남아 있지만 2026-12-13 B300 반납 뒤 엔트리 포인트 등록을 뺐습니다. 다섯째 종류가 생기면 `pyproject.toml`에 다시 넣습니다.) `key` 설정이 없으면
    `init()`에서 예외를 내고, agent는 그 플러그인을 로그만 남기고 건너뜁니다.
- 같은 에이전트에서 오픈소스 `cuda` 플러그인과 함께 쓸 수 없습니다. `agent.toml`에서 막습니다.
  **주의:** `allow-`/`block-compute-plugins`는 엔트리 포인트 이름이 아니라 **모듈 경로 접두사**로 맞춥니다
  (업스트림 `match_plugin_list`). 그래서 `cuda_frac`은 `labgpu.accelerator.cuda_frac`, `gpu_slot_N`은
  `labgpu.accelerator.gpu_slot` 모듈에 따로 두어 각각 막을 수 있게 했습니다.

  ```toml
  [agent]
  block-compute-plugins = ["ai.backend.accelerator.cuda_open"]
  ```

- 플러그인 설정(`plugin_config`)은 etcd `config/plugins/accelerator/cuda_frac/` 아래에서 읽습니다
  (Backend.AI는 엔트리 포인트 이름으로 설정 경로를 정합니다).

### 1.2 설정 키

| 키 | 기본값 | 의미 |
|---|---|---|
| `allocation_mode` | `"fractional"` | `"fractional"`이면 `cuda.shares`, `"discrete"`이면 `cuda.device`(오픈소스와 동일) |
| `shares_per_device` | `"1"` | GPU 1장이 몇 share인지. 기본은 **1 share = GPU 1장**이라 `0.5`는 반 장입니다. |
| `quantum_size` | `"0.05"` | 할당 최소 단위 |
| `allocation_strategy` | `"fill"` | Backend.AI `FractionAllocMap`의 전략. `"fill"`은 요청 하나를 가장 여유 있는 GPU부터 채워 **최소한의 GPU에** 담습니다. `"evenly"`는 요청을 여러 GPU에 고르게 쪼갭니다(1.0 → 0.5+0.5). 주의: 두 전략 모두 **서로 다른 세션을 한 GPU에 모아 담지는 않습니다**(4.열린 질문 참고). |
| `hook_path` | `<플러그인 체크아웃>/.venv/lib/libvgpu.so` | 호스트의 HAMi-core 라이브러리 경로. `scripts/install_hami_core.sh`가 root 없이 여기에 빌드해 넣습니다(Docker 안에서 빌드, HAMi-core 커밋 고정) |
| `reserved_memory` | `"0"` | 분할 할당 시 GPU별로 메모리 상한에서 빼 둘 바이트 수(CUDA 컨텍스트 여유분) |
| `sm_limit` | `"true"` | SM 사용률 제한(`CUDA_DEVICE_SM_LIMIT`)을 걸지 여부 |
| `device_mask` | 없음 | 쉼표로 구분한 GPU UUID 목록. 이 GPU들은 Backend.AI에 노출하지 않습니다. |
| `key` | `cuda_frac`: `"cuda"` / `gpu_slot_N`: **필수** | 플러그인 key. 슬롯은 `<key>.shares` 또는 `<key>.device`, 지표는 `<key>_mem`, `<key>_util`이 됩니다. 소문자·숫자·`-`만 씁니다. |
| `model_pattern` | `"*"` | 이 플러그인이 가져갈 GPU의 모델명 패턴(NVML 이름, 대소문자 무시, 쉼표로 여러 개, `*` 와일드카드) |
| `min_memory` / `max_memory` | 없음 | 가져갈 GPU의 총메모리 범위(`"60g"` 등). 같은 모델명의 메모리 변형(PRO 5000 48GB / 72GB)을 구분합니다. |
| `display_name` | 모델명 | WebUI에 보일 이름 (`human_readable_name`) |
| `display_unit` | `cuda`: `fGPU`/`GPU` · 그 밖의 key: 짧은 모델명(예: `PRO6000`) | WebUI가 숫자 뒤 단위이자 **세션 생성 화면의 가속기 종류 선택지 이름**으로 씁니다. 종류별 슬롯끼리 겹치지 않아야 구분됩니다. |

etcd 값은 모두 문자열로 들어오므로 문자열로 파싱합니다.

### 1.3 장치 식별

- 장치는 NVML로 조회합니다. `device_id`는 **NVML 인덱스 문자열**(`"0"`, `"1"`…)입니다.
- 컨테이너에 GPU를 붙일 때는 인덱스가 아니라 **UUID**(`GPU-xxxxxxxx-…`)로 요청합니다.
  CUDA 런타임 순서와 NVML 순서가 달라서 생기는 혼동을 막기 위해서입니다.
- `processing_units`는 100(퍼센트 단위)으로 둡니다. NVML은 SM 개수를 직접 주지 않고, 표시용으로만 쓰입니다.

### 1.4 강제(enforcement) 가능 여부 판정

`init()`에서 판정합니다.

1. NVML 초기화 실패, 또는 Docker에 `nvidia` 런타임이 없으면 → 플러그인 비활성(`enabled=False`).
2. `allocation_mode="fractional"`인데 `hook_path` 파일이 없으면 →
   **ERROR 로그를 남기고 `discrete` 모드로 강등**합니다. 강제할 수 없는 소수 할당은 내주지 않습니다.
3. `extra_info()`에 `fraction_enforced: "true"/"false"`를 넣어 관리자가 상태를 확인할 수 있게 합니다.

### 1.5 슬롯과 할당 맵

| 모드 | 슬롯 | 할당 맵 | 장치당 용량 |
|---|---|---|---|
| fractional | `cuda.shares` (COUNT) | `FractionAllocMap(quantum_size, allocation_strategy)` | `shares_per_device` |
| discrete | `cuda.device` (COUNT) | `DiscretePropertyAllocMap` | 1 |

`exclusive_slot_types = {"cuda.device", "cuda.shares"}`.

### 1.6 share → 제한값 계산 (`labgpu.fraction`)

장치 하나에 share `s`가 할당됐을 때, 비율 `f = s / shares_per_device`.

- `f ≥ 1` → 그 장치는 통째로 할당된 것이므로 **제한을 걸지 않습니다.**
- `f < 1` →
  - 메모리 상한(MiB) = `floor((f × 총메모리 − reserved_memory) / 2^20)`, 최소 1
  - SM 상한(%) = `ceil(f × 100)`, 1~100으로 자름

### 1.7 컨테이너 생성 인자 (`generate_docker_args`)

- `HostConfig.DeviceRequests = [{Driver: "nvidia", DeviceIDs: [<UUID>…], Capabilities: [["utility","compute","video","graphics","display"]]}]`
- 환경변수 (컨테이너 안에서는 붙은 GPU가 0부터 다시 번호가 매겨지므로 **로컬 인덱스**를 씁니다)
  - `LABGPU_DEVICE_UUIDS=<UUID>,<UUID>`: 컨트롤러가 소유자 GPU를 알아내는 데 씁니다.
  - fractional 모드에서 제한이 필요한 장치마다 `CUDA_DEVICE_MEMORY_LIMIT_<local_idx>=<MiB>m`
  - `sm_limit=true`이고 제한이 필요한 장치가 있으면 `CUDA_DEVICE_SM_LIMIT=<제한 장치들 중 최댓값>`
    (HAMi-core는 SM 제한을 전역 값 하나로 받습니다. 실제 노드에서 확인 필요)
  - HAMi-core를 넣을 때(fractional 모드, 강제 가능)는 GPU를 한 장 단위로 받은 세션에도 늘
    `CUDA_DEVICE_MEMORY_SHARED_CACHE=/tmp/labgpu-vgpu.cache`와 `LIBCUDA_LOG_LEVEL=1`을 넣습니다(사용자 결정 2026-10-12).
    HAMi-core는 컨테이너의 모든 GPU 프로그램(`nvidia-smi` 포함)에 올라오는데, 기본 로그 단계(2)는 실행할 때마다
    "Initializing", "Cleanup on exit" 같은 안내와, 공유 파일 위치가 없으면 경고를 출력합니다. 1은 오류만 남깁니다.
    HAMi-core의 한도 초과(`Device N OOM`)는 오류 단계라 그대로 보입니다. 사용자는 세션에서 이 값을 바꿔 다시 볼 수 있습니다.
- 할당이 비어 있으면 빈 dict를 돌려줍니다.

### 1.8 훅 라이브러리 (`get_hooks`)

- fractional 모드이고 강제 가능할 때만 `[hook_path]`를 돌려줍니다. Backend.AI agent가 이 파일을
  `/opt/kernel/libvgpu.so`로 마운트하고 `LD_PRELOAD`에 붙입니다.
- 이 라이브러리는 GPU를 한 장 단위로 받은 세션(메모리 한도 없음)에도 들어갑니다. 원본 HAMi-core는 이때 GPU 전체
  메모리(`cuDeviceTotalMem_v2`, 따라서 `cudaGetDeviceProperties().totalGlobalMem`)를 0으로 알려,
  PyTorch `expandable_segments`가 크기 0으로 주소 공간을 잡다가 `CUDA driver error: invalid argument`로 실패했습니다
  (2026-09-29 Secondary 사용자 세션). `scripts/hami-core-labgpu.patch`는 한도가 없으면 진짜 전체 메모리를
  돌려주게 고칩니다(사용자 결정). 이미 떠 있는 세션은 예전 라이브러리를 계속 쓰므로 세션을 새로 만들어야 적용됩니다.
  설치는 새 파일로 바꿔 넣으므로(`install`) 떠 있는 세션을 해치지 않습니다.
- **프로세스마다 다른 `CUDA_VISIBLE_DEVICES`.** 한 세션이 GPU 두 장을 받아 프로세스마다 `CUDA_VISIBLE_DEVICES=0`,
  `=1`로 나눠 쓰면, 원본 HAMi-core는 둘째 프로세스의 사용량도 0번 GPU에 기록했습니다. HAMi-core가 초기화하면서
  대응표(CUDA 번호 → NVML 번호)를 맞게 만든 직후, 같은 초기화 안에서 NVML을 초기화하며(`set_task_pid`)
  `nvml_preInit`이 대응표를 "그대로"로 덮어쓰기 때문입니다. 그래서 `nvidia-smi`가 0번 GPU에 두 프로세스의 합을,
  1번에 0을 보였고 `host pid is error`가 났습니다(2026-10-13 Primary, 공유 파일을 읽어 확인). 한도가 있는 세션이면
  0번 한도에 둘째 프로세스의 사용량까지 더해져 한도 전에 OOM이 나고 1번은 한도 검사가 빠집니다. 패치는 덮어쓴 뒤
  (`nvml_postInit`) GPU UUID 목록뿐 아니라 번호 목록도 다시 대응시킵니다(사용자 결정). 번호는 컨테이너 안 NVML
  순서로 봅니다(같은 모델 GPU면 CUDA 기본 순서와 같음). 고친 라이브러리로 `CUDA_VISIBLE_DEVICES=1` 프로세스의
  사용량이 1번에 기록되고 host pid도 찾는 것을 확인했습니다(2026-10-13 Primary).

### 1.9 기타 메서드

| 메서드 | 동작 |
|---|---|
| `generate_resource_data` | `CUDA_GLOBAL_DEVICE_IDS=<local>:<global>,…`, `CUDA_RESOURCE_VIRTUALIZED=1`(분할 장치가 있을 때) 또는 `0` |
| `get_attached_devices` | 장치별 `{"device_id", "model_name", "data": {"smp": SM%, "mem": 할당 메모리}}` |
| `restore_from_container` | 컨테이너의 resource spec에서 현재 모드의 슬롯 할당을 복원 |
| `gather_node_measures` | `cuda_mem`(bytes), `cuda_util`(%), 장치별·노드 합계 |
| `gather_container_measures` | **프로세스 단위로 귀속**합니다. NVML이 보고한 GPU 프로세스의 PID를 `/proc/<pid>/cgroup`으로 컨테이너 ID에 매핑해, 그 컨테이너 프로세스들의 메모리·SM 사용률만 합칩니다. 같은 GPU를 여러 컨테이너(분할 할당, 스팟)가 써도 서로의 사용량이 섞이지 않고, Backend.AI idle checker의 `cuda_util`도 정확해집니다. |
| `get_metadata` | fractional: `slot_name="cuda.shares"`, 표시 이름 `fGPU`, 소수 둘째 자리. discrete: `cuda.device`, `GPU` |

### 1.10 `device_alloc` 형태 호환 (`labgpu.devalloc`)

25.x는 `Mapping[SlotName, Mapping[DeviceId, Decimal]]`를, 최신 코드는 `DeviceAllocation`
(`units` 속성)을 넘깁니다. 모든 메서드는 입력을 먼저 `{slot: {device_id: Decimal}}`로 정규화합니다.

### 1.11 GPU 종류별 슬롯

한 노드에 여러 종류의 GPU가 있을 때, agent를 나누지 않고 **GPU 종류마다 슬롯 이름을 따로** 둡니다.
CPU·RAM은 agent 하나가 관리하므로 종류와 상관없이 유동적으로 쓰입니다.

- `gpu_slot_N`마다 `key`, `model_pattern`, `min_memory`/`max_memory`를 설정합니다. 설정은 etcd에 있어
  클러스터 전체가 공유합니다. 조건이 모델 기준이라 노드마다 따로 둘 필요가 없고, 맞는 GPU가 없는 노드에서는
  장치 0개인 플러그인이 됩니다(슬롯 용량 0).
- **중복 점유 방지.** 여러 플러그인이 같은 GPU를 가져가면 이중 할당이 됩니다. 각 플러그인은 `init()`에서
  가져갈 GPU의 UUID마다 점유 파일(`$LABGPU_CLAIM_DIR`, 기본 `/run/labgpu/claims`, 쓸 수 없으면 임시 디렉터리)을
  만듭니다. 같은 agent 프로세스(PID) 안에서 다른 플러그인이 이미 점유한 GPU가 있으면 **init을 실패**시킵니다.
  다른 PID가 남긴 파일(이전 실행)은 덮어씁니다.
- 같은 `key`를 두 플러그인에 주면 agent가 시작을 거부합니다(업스트림 동작).
- 이 방식을 쓸 때 `cuda_frac`은 막습니다: `block-compute-plugins = ["ai.backend.accelerator.cuda_open", "labgpu.accelerator.cuda_frac"]`.
  막지 않으면 모든 GPU를 가져가려다 점유 충돌로 한쪽이 init에 실패합니다(어느 쪽일지는 로딩 순서에 달림).
- 장치의 `device_name`은 플러그인 key입니다. agent의 affinity map이 이 이름으로 장치를 찾기 때문에,
  빠지면 할당 단계에서 "No suitable devices found"로 세션 생성이 실패합니다(E2E에서 발견).
- 운영자가 할 일 (연구실 구성 등록 스크립트: `scripts/register_slots.sh`):
  1. etcd `config/resource_slots`에 새 슬롯을 등록합니다(예: `cuda-pro6000.shares` → `count`). 매니저는 등록된
     슬롯만 WebUI에 넘깁니다.
     **26.x는 DB `resource_slot_types` 표에도 반드시 등록해야 합니다.** `agent_resources.slot_name`이 이 표를
     외래키로 참조하므로, 없는 슬롯을 agent가 보고하면 매니저의 heartbeat 처리가 매번
     `ForeignKeyViolationError`로 실패합니다(2026-09-26 Primary에서 확인). 이 표에 행을 넣는 매니저 API는 없고
     (`resource-slot-types`는 조회만), `backend.ai mgr fixture populate <파일>`이 정식 방법입니다.
     `scripts/slot_types_fixture.py`가 파일을 만들고 `scripts/register_slots.sh`가 마지막에 넣습니다.
     이미 있는 행은 건너뜁니다.
  2. **agent.toml `[resource] allocation-order`에 새 key를 모두 넣습니다.** 기본값
     `["cuda", "rocm", "tpu", "cpu", "mem"]`에 없는 key가 요청되면 agent가 `ValueError: '<key>' is not in list`로
     커널 생성을 거부합니다(25.12부터 있는 설정, E2E에서 발견).
  3. agent.toml `allow-compute-plugins`/`block-compute-plugins`를 모듈 경로로 적습니다
     (예: allow `["labgpu.accelerator"]`, block `["labgpu.accelerator.cuda_frac"]`).
  4. 이미지의 지원 가속기 목록(`ai.backend.accelerators` 라벨 또는 관리자 화면)에 새 key를 넣습니다.
  5. idle checker의 사용률 기준을 `<key>_util`, `<key>_mem`으로 적습니다.
  6. 자원 정책·프리셋에 종류별 슬롯(`cuda-pro6000.shares` 등)을 씁니다.
- **key 이름 규칙: `cuda-`로 시작합니다**(예: `cuda-pro6000`, 스팟은 `cuda-pro6000-spot`). WebUI 세션 런처는
  슬롯의 장치 이름(점 앞부분)이 이미지 라벨 `ai.backend.accelerators`의 항목 중 하나로 **시작하는** 가속기만
  보여 줍니다. 연구실 이미지 라벨에는 `cuda`가 있으므로, 이렇게 지으면 이미지를 다시 빌드하거나 매니저에서
  고치지 않아도 모든 종류와 스팟이 보입니다. 매니저는 이 라벨로 세션 생성을 막지 않습니다. WebUI가
  `cuda`를 특별 취급하는 곳은 슬롯 이름이 정확히 `cuda.device`, `cuda.shares`일 때뿐이라 영향이 없고,
  런처에 보이는 이름은 `display_name`, `display_unit`입니다.

#### 1.11.1 B300 임시 서버 (`i-B300-TMP`)

> **2026-12-13 반납, 제거됨(사용자 결정).** 서버는 반납되었고 `gpu_slot_5`/`gpu_spot_5` 엔트리 포인트, `register_slots.sh`의
> B300 줄, etcd의 `gpu_slot_5` 설정과 `cuda-b300.shares` 슬롯 정의를 뺐습니다. 아래는 기록으로만 남깁니다.

약 1개월 동안 연구실 클러스터에 합류하는 임시 서버입니다. NVIDIA B300 SXM6 8장(장당 약 275GB), 드라이버 580 /
CUDA 13입니다. 기존 종류와 똑같은 방식으로 종류 하나를 더 등록합니다. 코드 구조는 바뀌지 않습니다.

| 항목 | 값 |
|---|---|
| 주인 슬롯 | 엔트리 포인트 `gpu_slot_5`, key `cuda-b300`, 슬롯 `cuda-b300.shares` (HAMi-core가 없어 장 단위로 돌아가면 `cuda-b300.device`, 1.5) |
| 스팟 슬롯 | **사용하지 않음.** B300은 스팟으로 빌려주지 않고 주인(reserved) 전용으로만 돕니다. 코드의 `gpu_spot_5`(key `cuda-b300-spot`)는 그대로 두지만 이 서버에서는 쓰지 않습니다(etcd에 `gpu_spot_5` 설정이 없을 때 이 슬롯이 자리를 보고하지 않는지는 UNVERIFIED). etcd와 `resource_slot_types`에도 등록하지 않습니다. |
| 모델 매칭 | `model_pattern = "*B300*"` (대소문자 무시). NVML 이름이 `NVIDIA B300 SXM6 AC`, `NVIDIA B300` 등 무엇이든 맞고, 기존 패턴(`*PRO 6000*`, `*PRO 5000*`, `*A6000*`)과 겹치지 않습니다. 메모리 경계(`min_memory`/`max_memory`)는 두지 않습니다(이 종류는 한 가지뿐). |
| 표시 | 주인 `display_name` "B300", `display_unit` `B300`. 스팟 `display_name` "B300 Spot", `display_unit` `B300-SPOT`. 설정이 없어도 key에서 같은 이름이 나옵니다(`key_label`). |
| `device_name` | 플러그인 key와 같습니다(`cuda-b300`). 코드가 그렇게 채우므로 운영자가 할 일은 없습니다. |
| agent 설정 | `[resource] allocation-order`에 `cuda-b300` 추가(`cuda-b300-spot`은 넣지 않음, README 3-1 참고). 스팟 플러그인은 이 agent에서 쓰지 않습니다(스팟 플러그인은 모듈 `labgpu.accelerator.gpu_spot` 하나에 모여 있어 `gpu_spot_5`만 따로 막을 수 없으므로, etcd에 설정을 두지 않는 방식으로 끕니다). 빠지면 이 종류 세션만 만들어지지 않습니다. |
| WebUI | 수정 없음. `cuda-` 접두어 규칙(1.11)과 `labAcceleratorGroups`가 슬롯 이름에서 모델을 뽑으므로 새 종류가 자동으로 나옵니다. 서버(리소스 그룹) 배치는 매니저의 scaling group 설정을 따릅니다. |
| 스팟 대여 | **하지 않음(사용자 결정).** B300은 reserved 전용이며 스팟 플러그인을 이 agent에 올리지 않습니다. 이 서버의 대여 감시기는 꺼 둡니다(`monitor_enabled = "false"` 또는 노드별 설정, 2.13). |

B300에서 확인되지 않은 것(3.2 표 참고): HAMi-core(`libvgpu.so`)가 Blackwell Ultra(B300, 드라이버 580 / CUDA 13)에서
메모리·SM을 실제로 제한하는지, cuda-checkpoint가 B300과 8장 SXM 구성(NVLink/NVSwitch)에서 옮기기에 성공하는지,
NVML의 프로세스별 정보와 PID 매핑이 이 서버에서 나오는지. 확인 전에는 fGPU 소수 할당과 스팟 옮기기를 믿지 않습니다.
HAMi-core가 동작하지 않으면 1.5대로 ERROR를 남기고 장 단위로 돌아갑니다.

### 1.13 세션별 GPU 대여 통계

WebUI 세션 세부 화면(5장)이 "내 GPU가 지금 스팟에 빌려 나가 있는가"를 보여 줄 수 있도록, 플러그인이
세션(컨테이너)별 통계 두 개를 함께 보고합니다. 매니저는 25.8부터 세션 통계(`live_stat`)를 Prometheus에서
읽으며, 통계 이름을 가리지 않으므로 이 값도 세션 주인의 권한으로 조회됩니다.

| 통계 | current | capacity |
|---|---|---|
| `<key>_lent` | 이 세션이 받은 이 종류 GPU 중 지금 스팟에 빌려준 수 | 이 세션이 받은 이 종류 GPU 수 |
| `<key>_lent_since` | 가장 먼저 빌려준 시각(유닉스 초), 없으면 0 | 항상 1 |
| `<key>_lendable` | 이 세션이 받은 이 종류 GPU 중 지금 스팟을 받을 수 있는(LENDABLE이거나 LENT) 수 | 이 세션이 받은 이 종류 GPU 수 |

`<key>_lendable`은 "빌려주지 않음"과 "빌려줄 수 있음(주인이 쉬어서 스팟을 받을 수 있지만 아직 스팟이 없음)"을
화면에서 나누기 위한 것입니다(사용자 결정 2026-10-12). 스팟이 꺼져 있으면(`spot_enabled = false`) 0입니다.

`<key>_lent_since`의 capacity를 늘 1로 두는 이유: 매니저는 최근 시간 창(`[metric] timewindow`, 기본 1시간)의
통계를 에이전트 서비스 ID 구분 없이 **더해서** 돌려줍니다. 에이전트가 재시작되면 새 서비스 ID가 생겨 같은
세션 값이 한동안 2배, 3배로 합쳐집니다(업스트림 동작, 26.8.3에서 확인, 기존 `*_util` 등도 같음). capacity 합이
곧 중복 배수 k가 되므로, 화면은 모든 값을 k로 나눠 원래 값을 되살립니다.

- 출처는 같은 노드 스팟 컨트롤러의 현황 파일입니다. 설정 키 `spot_status_path`(기본
  agent `[agent] var-base-path` 아래 `labgpu/status.json`)로 위치를 바꿀 수 있습니다.
- 파일이 없거나 60초보다 오래됐으면(`spot_status_max_age`) 두 통계를 **보고하지 않습니다**. 모르는 상태를
  "빌려주지 않음"으로 보여 주지 않기 위해서입니다.
- 세션이 받은 GPU는 컨테이너 환경변수 `LABGPU_DEVICE_UUIDS`로 알아냅니다(컨테이너별로 한 번만 조회해 기억).

### 1.14 세션 안에서 링크를 사용자 브라우저로 열기 (`labgpu.browser`)

세션 안 프로그램(`gh auth login`, Claude Code 로그인, `python -m webbrowser` 등)이 브라우저를 열려고 하면,
컨테이너에는 브라우저가 없어 실패합니다. 브라우저는 사용자 PC에 있고 컨테이너에서 PC로 가는 길이 없으므로,
PC의 WebUI 데스크톱 앱이 Backend.AI를 거쳐 세션에서 요청을 가져가 엽니다(사용자 결정 2026-10-17). 처음에는
VS Code 화면의 IPC 소켓을 빌렸으나, 그 화면이 열려 있을 때만 동작해서 tmux·ttyd 사용에 맞지 않아 바꿨습니다.

- **붙이는 것** (GPU를 받은 세션마다, 플러그인 키별로 따로):
  - `/opt/labgpu/browser-<key>/xdg-open`: 읽기 전용 스크립트. `http`, `https`, `mailto` 주소를
    `/home/work/.labgpu-browser/` 아래 첫 번째(이름순) 쓰기 가능한 파일에 한 줄(`<나노초> <주소>`)로 덮어쓰고 0으로
    끝납니다. 파일이 없으면 주소를 출력하고 1, 그 밖의 주소는 3으로 거부합니다.
  - `/home/work/.labgpu-browser/<key>`: 요청 파일. 마운트가 아니라 커널의 scratch 작업 폴더에 플러그인이 직접
    만드는 보통 파일입니다(호스트 `<scratch>/work/.labgpu-browser/<key>`, `generate_mounts`가 받는 설정 폴더
    `<scratch>/config/<key>` 옆, 폴더 777·파일 666). agent는 플러그인 마운트를 모두 읽기 전용으로 붙여서
    (`agent.py`의 `_mount`, 26.8.3), 파일을 마운트하면 세션이 쓸 수 없었습니다(2026-10-17 Secondary에서 확인).
    agent가 scratch를 만든 뒤 `generate_mounts`를 부르므로 이때 폴더가 있습니다. 세션이 시작할 때부터 있으므로
    앱이 읽을 때 "파일 없음" 오류가 나지 않습니다(없는 파일을 읽으면 매니저와 agent가 매번 오류 기록을 남김).
  - 환경변수 `BROWSER=/opt/labgpu/browser-<key>/xdg-open`: 컨테이너의 모든 프로세스(tmux 서버 포함)가 받습니다.
  - `/etc/profile.d/labgpu-browser-<key>.sh`: `BROWSER`를 보지 않는 프로그램을 위해 로그인 셸의 PATH 맨 앞에
    위 폴더를 넣습니다.
- **데스크톱 앱 (WebUI 포크):** 로그인해 있는 동안 내 RUNNING 세션마다 3초마다 Backend.AI
  `POST /session/<id>/download_single?file=.labgpu-browser/<key>`로 요청 파일을 읽습니다. `<key>`는 세션이 받은
  슬롯 이름(`<key>.shares`, `<key>.device`) 중 이름순 첫 번째로, 스크립트가 고르는 파일과 같습니다. 줄이 바뀌었고
  앱이 켜진 뒤에 쓰인 것이면 그 주소를 기본 브라우저로 엽니다(`shell.openExternal`, `http`·`https`·`mailto`만).
  - 실측(2026-10-17 Primary): 있는 파일 읽기 0.05~0.24초, 없는 파일은 500과 양쪽 오류 기록.
- **키별 경로인 이유:** 한 세션이 여러 GPU 종류를 받으면 플러그인마다 마운트를 돌려줍니다. 같은 대상 경로를 두 번
  마운트하면 컨테이너를 만들지 못하므로 키마다 경로를 나눕니다.
- **한계:** GPU를 받지 않은 세션에는 붙지 않습니다. 데스크톱 앱이 켜져 있지 않거나 웹 브라우저로 WebUI를 쓰면
  열리지 않고, 스크립트가 출력한 주소를 직접 열어야 합니다. 최대 3초 늦게 열립니다.

### 1.12 가짜 NVML 모드 (개발·시험 전용)

환경변수 `LABGPU_FAKE_NVML=<json 파일>`이 있으면 NVML 대신 이 파일을 읽습니다(매 호출마다 다시 읽음).
GPU가 없거나 다른 구성의 서버를 흉내 낼 때 씁니다.

```json
{"driver": "fake",
 "gpus": [{"uuid": "GPU-p6000-1", "name": "NVIDIA RTX PRO 6000", "memory": "96g",
           "used": "0", "util": 0,
           "processes": [{"pid": 1234, "mem": "4g", "sm": 30, "container": "<64자리 컨테이너 ID>"},
                         {"pid": 900, "mem": "200m", "name": "Xorg"}]}]}
```

- 플러그인: `nvidia` 런타임 확인을 건너뛰고, 컨테이너에 GPU를 붙이지 않습니다(`DeviceRequests` 없음).
  환경변수(`LABGPU_DEVICE_UUIDS`, HAMi-core 제한값)는 그대로 넣습니다. 시작할 때 WARNING을 남깁니다.
- 컨트롤러: `--gpus`를 붙이지 않습니다. PID→컨테이너 매핑은 파일의 `container` 필드를 씁니다.

---

## 2. 스팟: `labgpu-spot` 감시기와 `gpu_spot_N` 플러그인

스팟은 Backend.AI WebUI 세션 런처에서 고르는 실행 모드입니다. 스팟 세션도 보통 Backend.AI 세션이고,
런처의 AI 가속기 종류에서 `PRO6000-SPOT`처럼 "스팟" 종류를 고르면 됩니다(2.12). 노드마다 도는
`labgpu-spot` 감시기가 GPU가 주인에게서 놀고 있는지 판정하고(2.1~2.4), 스팟 세션이 쓸 수 있는 GPU
위에만 있도록 옮기거나 멈춰 두거나 내보냅니다(2.12).

### 2.1 개념

- **소유자(owner)**: Backend.AI 커널 컨테이너(라벨 `ai.backend.kernel-id`가 있음)이면서 GPU가 붙어 있는 것.
- **점유(claimed) GPU**: 소유자 컨테이너가 하나라도 붙어 있는 GPU.
- **스팟 세션**: `gpu_spot_N` 슬롯을 받은 세션. 컨테이너 환경변수 `LABGPU_SPOT=1`로 구분하고, 소유자로
  치지 않습니다. 그 프로세스(SPOT)는 붙어 있는 GPU(`LABGPU_SPOT_UUIDS`) 위에 있는 한 소유자 활동으로
  보지 않습니다. 붙지 않은 GPU에 나타나면 정체불명입니다.
- **정체불명(unknown) 프로세스**: GPU를 쓰는데 소유자 컨테이너가 아닌 프로세스(호스트 프로세스,
  Backend.AI 밖의 컨테이너). **소유자 활동으로 간주**합니다(안전 우선).
- **무시하는 프로세스(ignored)**: 컨테이너 밖(호스트)에서 돌면서 이름이 `ignored_processes`에 있는
  프로세스. 워크스테이션 GPU에 늘 떠 있는 화면 서버(`/usr/lib/xorg/Xorg`)처럼, 있어도 소유자 활동이
  아닌 것들입니다. 활동 판정에서 빼고 정체불명으로도 보지 않습니다. 이 프로세스가 쓰는 GPU 메모리는
  "사용 중"에 이미 들어 있어 빌려줄 양에서 자동으로 빠지고, 크게 늘면 "여유 메모리 부족" 조건으로
  회수됩니다. 이름은 `/proc/<pid>/comm`으로 비교하며, 컨테이너 안의 프로세스는 이름이 같아도 무시하지
  않습니다(컨테이너가 이름만 바꿔 빠져나가지 못하게).

### 2.2 감시기 설정

Backend.AI의 다른 플러그인 설정처럼 **etcd**에 둡니다. 감시기를 띄우는 스팟 플러그인의 설정 아래
`monitor/<구역>/<키>`입니다(예: `config/plugins/accelerator/gpu_spot_1/monitor/idle/idle_minutes` = `"10"`).
값은 모두 문자열로 넣으며, 목록(`ignored_processes`)은 쉼표로 구분합니다. 넣지 않은 키는 아래 기본값입니다.
개발용 `labgpu-spot` CLI는 같은 구역을 TOML 파일(`-c`)로도 읽습니다.

```toml
[controller]
poll_interval = 5            # 초
state_dir = "<var-base-path>/labgpu"   # 기본값: agent의 [agent] var-base-path 아래 (2.13)
resume_max_age_seconds = 600 # 재시작 때 이보다 최근에 저장된 판정 상태만 이어 받음 (2.10)

[idle]
idle_minutes = 10            # 소유자가 이만큼 연속으로 쉬어야 빌려줌 (사용자 결정 2026-10-12, 이전 30)
owner_util_threshold = 5     # %, 소유자 프로세스 SM 사용률 합이 이 값을 넘으면 활동
owner_mem_delta_mib = 512    # 소유자 GPU 메모리가 기준보다 이만큼 늘면 활동
owner_cpu_threshold = 0.5    # 코어 수, 소유자 컨테이너 CPU 사용량이 넘으면 활동 (0이면 끔)
unclaimed_grace_seconds = 60 # 아무도 안 붙은 GPU를 빌려주기 전 대기
ignored_processes = ["Xorg"] # 호스트에서 늘 GPU를 쓰는, 소유자 활동이 아닌 프로세스 이름

[reclaim]
mem_reserve_mib = 2048       # 빌려줄 수 있는 메모리 = 총 − 현재 사용 − 이 값

[spot]
enabled = true               # false면 스팟 자리를 0으로 보고하고, 도는 스팟은 내보냄
cuda_checkpoint = "..."      # 기본: <플러그인 체크아웃>/.venv/bin/cuda-checkpoint, 없으면 PATH
                             # (scripts/install_cuda_checkpoint.sh가 root 없이 거기에 설치)
checkpoint_timeout_seconds = 60
oom_grace_seconds = 60       # OOM 오류 뒤에도 주인 GPU에 남아 있으면 이만큼 뒤 멈춰 둠 (저장할 시간)

[pool]                       # 스팟 공유 풀(2.16). 기본 꺼짐. 키 설명은 2.16.1
enabled = false
```

### 2.3 관측 (매 틱)

GPU마다 다음을 모읍니다. 하나라도 실패하면 그 GPU는 **UNKNOWN**입니다.

- NVML: UUID, 인덱스, 총/사용 메모리, 실행 중인 compute 프로세스(PID, 사용 메모리),
  프로세스별 SM 사용률 샘플(`nvmlDeviceGetProcessUtilization`, 직전 틱 이후 샘플의 최댓값)
- PID → 컨테이너 ID: `/proc/<pid>/cgroup`에서 64자리 16진수 ID를 찾습니다.
- 프로세스 이름: `/proc/<pid>/comm` (무시 목록 비교용).
- Docker: 실행 중인 소유자 컨테이너와 그 GPU(UUID) 목록. 다음 순서로 찾습니다.
  1. 환경변수 `LABGPU_DEVICE_UUIDS` (cuda_frac 플러그인)
  2. `HostConfig.DeviceRequests[].DeviceIDs` (Driver `nvidia`; `GPU-`로 시작하면 UUID, 아니면 NVML 인덱스)
  3. 환경변수 `NVIDIA_VISIBLE_DEVICES` (값이 `all`이면 모든 GPU). **컨테이너 런타임이 `nvidia`일 때만** 봅니다. CUDA
     이미지는 이 값을 기본으로 `all`로 두므로, GPU를 받지 않은 CPU 세션(`runc`, `DeviceRequests` 없음)이 모든 GPU의
     소유자로 잡혀 30분 대기 규칙 때문에 스팟 자리가 0이 되던 문제가 있었습니다(2026-09-28 Secondary).
- 소유자 컨테이너 CPU 사용량: `State.Pid`의 cgroup v2 `cpu.stat`의 `usage_usec` 변화량 / 경과 시간.
  읽을 수 없으면 CPU 조건은 건너뜁니다.

### 2.4 GPU 상태 기계 (`labgpu.spot.detector`)

```
            활동 감지                      idle_minutes 경과
  BUSY ◄───────────────── IDLE ──────────────────────────► LENDABLE
   ▲ ▲                     ▲                                  │ 스팟 시작
   │ │ 활동 감지           │ 스팟 종료(작업 완료)              ▼
   │ └──────────────── RECLAIMING ◄──── 회수 조건 ─────── LENT
   │                                                         
 UNKNOWN (관측 실패: 모든 상태에서 진입, 회수 수행, 복구 시 BUSY로)
```

틱마다 GPU의 **활동 여부**를 판정합니다. 다음 중 하나라도 참이면 활동입니다.

1. 소유자 프로세스 SM 사용률 합 > `owner_util_threshold`
2. 소유자 프로세스 메모리 합 > 기준값 + `owner_mem_delta_mib` (기준값은 마지막 활동 시점의 소유자 메모리.
   메모리가 줄면 기준값도 따라 내려갑니다)
3. 소유자 컨테이너 CPU 사용량 > `owner_cpu_threshold`. CPU는 컨테이너 단위로만 잴 수 있어서, GPU를 여러 장 받은
   세션은 그 값이 모든 GPU에 적용됩니다. 그래서 **그 GPU에 소유자 프로세스가 없고 같은 세션의 다른 GPU에는 있으면**,
   그 GPU에는 이 세션의 CPU를 세지 않습니다(사용자 결정 2026-10-17). CPU는 다른 GPU의 작업에 쓰이는 것이고, 손대지
   않은 GPU를 빌려줘도 그 작업에 지장이 없기 때문입니다. 소유자가 나중에 그 GPU를 쓰기 시작하면 1·2·5로 바로 회수합니다.
   세션의 어느 GPU에도 프로세스가 없으면(데이터 준비, 에폭 사이 등) 지금처럼 모든 GPU에 CPU를 셉니다. 메모리만 잡고
   쉬는 소유자 프로세스가 그 GPU에 있어도 CPU를 셉니다(주인 우선).
4. 정체불명 프로세스가 GPU를 쓰고 있음
5. 점유한 소유자 컨테이너 집합이 **늘어남**(새 세션이 이 GPU를 받음)

판정 규칙:

- 활동이면 `last_active = now`, 상태는 BUSY. 빌려준 상태였다면 **회수**합니다.
- 점유 GPU: `now − last_active ≥ idle_minutes`이면 LENDABLE.
- 비점유 GPU(소유자 없음): `now − last_active ≥ unclaimed_grace_seconds`이면 LENDABLE.
- 컨트롤러가 막 시작했을 때는 모든 GPU를 BUSY(`last_active = 시작 시각`)로 둡니다.
  즉 재시작 후 최소 `idle_minutes`(비점유는 grace) 동안은 새로 빌려주지 않습니다. 단, 최근에 저장된 판정 상태가
  있으면 그것을 이어 받습니다(2.10).

빌려준(LENT) 상태에서는 위 활동 조건에 더해 다음도 **회수 조건**입니다.

- 스팟 메모리를 뺀 GPU 여유 메모리 < `mem_reserve_mib / 2` (스팟 말고 누군가 예상 밖으로 메모리를
  잡은 것입니다)
- 주인이 아직 충분히 쉬지 않았음(`idle_for` < 대기 시간): 스팟이 LENDABLE이 아닌 GPU에서 시작한 경우
- UNKNOWN 진입

GPU에 스팟 프로세스가 있으면 LENT(회수 조건이 있으면 RECLAIMING)입니다. 스팟 프로세스는 활동으로 치지
않으므로 스팟이 돌아도 주인의 유휴 시간은 계속 늘어납니다.

### 2.9 CLI `labgpu-spot`

| 명령 | 동작 |
|---|---|
| `labgpu-spot daemon [-c spot.toml]` | 감시기를 앞에서 실행 (개발·디버깅용. 운영에서는 agent 안에서 돕니다, 2.13) |
| `labgpu-spot status` | GPU별 상태와 그 위의 스팟, 멈춰 둔 스팟, 진행 중인 작업 |


### 2.9.1 현황 파일 `<state_dir>/status.json`

매 틱 원자적으로 다시 씁니다. `labgpu-spot status`와 플러그인(1.13)이 읽습니다.

```json
{"updated_at": 1790000000.0, "spot_enabled": true, "can_move": true,
 "gpus": [{"uuid": "GPU-...", "state": "LENT", "lendable": false, "must_reclaim": false,
           "reasons": [], "lendable_memory": 0, "idle_for": 7800.0, "model": "NVIDIA RTX PRO 6000 ...",
           "lent_job": "3f2a9c1b7d4e", "lent_since": 1789992200.0,
           "spots": [{"container": "3f2a9c1b7d4e", "share": 0.5, "seen": 1789992190.0}], "spot_share": 0.5,
           "spot_capacity": 99807657984}],
 "parked": [{"container": "8f77fe432325", "from": "GPU-...", "since": 1790000000.0}],
 "busy": {"8f77fe432325": "Move"},
 "spot_sessions": {"3f2a9c1b7d4e": {"state": "running", "gpu": "GPU-...", "since": 1789992200.0},
                   "8f77fe432325": {"state": "parked", "gpu": "GPU-...", "since": 1790000000.0}}}
```

- `lent_job`: 그 GPU 위 첫 스팟 세션 컨테이너 ID 앞 12자리, 없으면 `null`. `lent_since`: 그 GPU에서 스팟을
  처음 본 시각.
- `spots`: 그 GPU 위 스팟 세션 전부와 각자의 몫. 아직 GPU 프로세스가 없는 스팟은 배정받은 조각의 GPU(`LABGPU_SPOT_PIECES`,
  옮겨졌으면 옮겨 간 GPU)에 `"idle": true`로 들어갑니다(규칙 1-1). 여기의 `share`는 세션 전체 양이 아니라 **그 GPU의 조각 몫**입니다. `seen`은 감시기가 그 컨테이너를 처음 본 시각. `spot_share`: 몫의 합(0~1). `spot_capacity`: 스팟 전체가 쓸 수 있는
  메모리(전체 - 스팟을 뺀 사용량 - `mem_reserve_mib`, 바이트). 스팟 플러그인이 새 세션의 GPU와 메모리 상한을 정할 때 씁니다.
- `pool`(2.16.5, 구현됨): 풀이 꺼져 있으면 `{"enabled": false}`. 켜져 있으면 `enabled`, `cpu_cores`, `mem_gib`(명목 크기), `max_sessions`,
  `mem_floor_gib`, `mem_pressure`(노드 MemAvailable이 바닥 밑), `sessions`(지금 스팟 세션 수), `requested_cpu_cores`,
  `requested_mem_gib`(스팟 컨테이너가 요청한 cpuset 코어 수와 메모리 한도의 합, `docker inspect`). 풀이 켜져 있으면 빈 스팟은
  `spots`에 `"idle": true`로 남지만 `spot_share`에는 들어가지 않습니다.
- `spot_enabled`가 `false`면 스팟 플러그인은 자리를 0으로 봅니다. `can_move`는 cuda-checkpoint를 쓸 수 있는지.
- `spot_sessions`: 감시기가 아는 스팟 세션마다(컨테이너 ID 앞 12자리) 지금 상태(2.14). 앞에 있는 것이 우선입니다.
  - `held`: 받지 않은 GPU에서 잡혀 멈춰 둠, 자동으로 되살리지 않음(규칙 10). `gpu`는 잡힌 GPU, `since`는 멈춘 시각.
  - `parked`: 주인이 돌아와 회수되었고 옮길 곳이 없어 멈춰 둠, 빈 GPU를 기다림(규칙 5). `gpu`는 원래 GPU.
    GPU 프로세스가 없는 스팟이 다시 배정될 GPU를 기다리는 경우(규칙 1-2)도 `parked`입니다. `since`는 기다리기 시작한 시각.
  - `oom`: 옮길 곳이 없어 OOM 오류를 보냈고 아직 GPU에 있음(규칙 4). `since`는 오류를 보낸 시각.
  - `running`: GPU에서 도는 중. `since`는 그 GPU에서 처음 본 시각.
  - `idle`: GPU 프로세스가 아직 없음(규칙 1-1). `gpu`는 받은 GPU, `since`는 `null`.

### 2.10 재시작

감시기는 매 틱 판정 상태를 `<state_dir>/monitor.json`에 씁니다: GPU마다 유휴 시간(`now − last_active`), 메모리
기준값, 붙어 있던 소유자 컨테이너, 그리고 스팟 세션마다 받은 GPU(`assigned`), 마지막으로 준 메모리 상한(`caps`),
OOM 오류로 한도를 1MiB로 낮춘 세션(`limited`).

- **재시작 때 이어 받기(사용자 결정 2026-10-12).** 저장 시각이 `resume_max_age_seconds`(기본 600초) 안이면 위 상태를
  이어 받습니다. 예전에는 재시작하면 모든 GPU를 방금 쓴 것으로 보아, 돌던 스팟이 "주인이 충분히 쉬지 않음"으로
  곧바로 회수되었습니다(2026-10-12 Secondary, 재시작마다 스팟이 멈춤).
  - 유휴 시간은 저장된 값에서 이어 갑니다. 꺼져 있던 동안은 쉰 시간으로 치지 않습니다(관측하지 못한 시간을 쉰 것으로
    가정하지 않음, 원칙 2).
  - 소유자 컨테이너 목록도 이어 받으므로, 꺼져 있던 동안 새로 GPU를 받은 세션은 첫 틱에 "새 소유자"로 활동이 됩니다.
    소유자가 그 사이 GPU를 쓰기 시작했다면 첫 틱의 사용률, 메모리, CPU 판정으로 바로 회수됩니다.
  - `assigned`를 이어 받지 않으면 옮겨진 스팟이 처음 받은 GPU(`LABGPU_SPOT_PIECES`)를 기준으로 판정되어 "받지 않은 GPU를
    씀"(규칙 10)으로 붙잡히므로, 지금 있는 컨테이너에 한해 이어 받습니다.
- 저장된 상태가 없거나, 오래됐거나, 읽을 수 없으면 예전처럼 모든 GPU를 방금 쓴 것으로 보고 유휴 시간을 처음부터 잽니다.
- 저장된 상태에 없는 스팟 세션(새 세션, 또는 저장된 상태 없이 재시작한 뒤 처음 보는 세션)은 컨테이너 안
  `/tmp/labgpu-spot-env`(이전 감시기가 규칙 6에 따라 쓴 파일)를 세션 사용자로 한 번 읽어, 마지막으로 배정된 GPU와
  한도가 1MiB로 내려가 있는지를 이어 받습니다. 파일이 없으면(새 세션) 플러그인이 넣은 환경변수를 씁니다.
- 멈춰 둔 스팟 목록은 `<state_dir>/parked.json`에 남기고 재시작 때 이어 받습니다. 진행 중이던 이동은 끝난 뒤 종료합니다.
- **GPU를 잃은 세션은 재시작 뒤에도 장치를 열지 않습니다(2026-10-24, Primary에서 확인된 문제).** `lost_gpu`(멈춰 둔 기록이
  지워져 GPU를 기다리는 세션)는 메모리에만 있어서, 재시작하면 `parked.json`도 비어 그 세션이 새 세션처럼 보이고 받았던
  GPU(주인이 쓰는 중일 수 있음)의 `/dev/nvidia<minor>`가 다시 `666`이 되었습니다. 그래서 장치 열기는 기록이 아니라
  **지금 판정**을 봅니다(2.12 규칙 10).

### 2.11 로그

관측 실패와 Docker 오류를 로그로 남깁니다. 판정 사유는 현황 파일의 `reasons`에 들어갑니다.


### 2.12 스팟 실행 모드

> 2026-10-24 결정으로 스팟 CPU·RAM 풀, GPU 몫 미예약, GPU 안 쓰는 스팟은 정리하지 않음 정책이 2.16에 추가되었습니다. 규칙 1-1은 2.16.4가 대체합니다. **구현됨(GPU 쪽과 슬롯 보고): `monitor/pool/enabled = "true"`인 노드에서만 적용되고, 꺼져 있으면(기본) 이 절의 동작 그대로입니다.**

**Backend.AI 쪽 (`gpu_spot_1..4` 플러그인, `labgpu.accelerator.spot_plugin`)**

- 각 플러그인은 GPU 종류 하나를 맡아 `<key>.shares` 슬롯을 냅니다(예: key `cuda-pro6000-spot` →
  `cuda-pro6000-spot.shares`). **소수로 요청할 수 있습니다**(사용자 결정, 0.01 단위). 세션 하나가 받는 양 `s`는
  GPU 장 수로 센 양이며 1을 넘어도 됩니다(GPU 한 장 = 1).
- **조각과 기본 단위(사용자 결정 2026-12-12).** 이전의 "`s` ≤ 1, 한 세션은 GPU 한 장 안에서만" 규칙(커밋 5aca447,
  afaa714)은 사용자가 승인한 적이 없어 폐기합니다.
  - 종류마다 기본 할당 단위 `unit`(설정 키, 기본 `1.0`, 0.01 단위, 0 초과 1 이하)이 있습니다. 요청 `s`는 `unit`
    크기의 조각들과, 나누어 떨어지지 않으면 남은 작은 조각 하나로 잘립니다(`unit` 1.0에서 1.5 = 1.0 + 0.5,
    `unit` 0.5에서 1.5 = 0.5 × 3).
  - 조각마다 GPU를 하나씩 고르며(아래 GPU 고르기), 조각들은 여러 GPU에 나뉘어 들어갈 수 있습니다. 같은 GPU에
    두 조각이 들어가면 그 GPU의 몫은 두 조각의 합입니다(GPU 한 장의 몫 합은 1 이하).
  - 세션에는 **받은 조각이 있는 GPU만**, 각 GPU에서 받은 몫만큼만 보입니다(아래 메모리 제한).
  GPU 한 장에는 몫의 합이 1이 될 때까지 스팟 조각이 여럿 들어갑니다. 슬롯 이름이 `.shares`로 끝나야 WebUI 세션 런처가 소수 입력을 허용합니다. 설정 키: `key`(필수), `model_pattern`, `min_memory`, `max_memory`,
  `device_mask`(1.2와 같은 GPU 선택), `display_name`, `display_unit`, `spot_status_path`, `spot_status_max_age`, `unit`(기본 조각 크기, 위),
  `monitor_enabled`(기본 `true`, 2.13), `monitor/<구역>/<키>`(감시기 설정, 2.2).
- 표시 이름은 `display_name`, `display_unit`으로 정합니다(`scripts/register_slots.sh`는 주인 슬롯 이름 + " Spot",
  예: "PRO 6000 Spot"). 설정이 없으면 **노드의 GPU와 상관없이 key에서** 만듭니다(`cuda-pro5000-72-spot` →
  "PRO5000-72 Spot", 단위 `PRO5000-72-SPOT`). 매니저는 슬롯마다 표시 정보를 하나만 두고 어느 agent가 보고한
  것이든 쓰므로, 그 GPU가 없는 노드도 같은 이름을 보고해야 합니다.
  설정하지 않은 `gpu_spot_N`은 건너뜁니다.
- GPU를 차지하지 않습니다(1.11의 중복 점유 검사 대상 아님). 같은 GPU를 주인 쪽 플러그인이 그대로 갖습니다.
- 장치는 종류마다 가상 장치 하나(`spot`)이고 할당 맵은 소수 할당(`FractionAllocMap`, 양자 0.01)입니다. agent는
  할당 맵을 시작할 때 한 번만 만들기 때문에 할당 맵 용량은 그 종류 GPU 수로 둡니다. 대신 `available_slots`가
  **지금 LENDABLE이거나 LENT인 그 종류 GPU 수**(GPU 한 장 = 1)를 보고하고(현황 파일, 없거나 오래됐으면 0), agent가
  30초마다 이를 매니저에 다시 알리므로 매니저는 빈자리가 있을 때만 스팟 세션을 배정합니다. 자리가 없으면 세션은
  대기(PENDING)합니다.
  - 한계: 매니저는 합계만 보므로, 두 GPU에 0.6씩 차 있으면 합계로는 0.8이 남아도 1.0 조각이 들어갈 GPU는
    없습니다(조각남). 이때 플러그인은 그 조각을 몫이 가장 많이 남은 GPU에 두되 메모리 상한은 그 GPU에 남은 몫만큼만
    주고 WARNING을 남깁니다. 감시기가 자리가 나는 대로 옮기며(3-1), 그 전에는 요청보다 적은 메모리로 돕니다.
- **GPU 고르기와 메모리 제한.** 새 스팟 세션이 쓸 GPU는 플러그인이 고릅니다. 현황 파일에서 LENDABLE이거나
  회수 조건 없이 LENT인 GPU 가운데, 남은 몫(1 - 이미 올라간 스팟 몫의 합 - 최근 120초 안에 이 플러그인이 새 세션에
  준 몫 가운데 감시기가 아직 현황 파일에 올리지 않은 것)이 조각 크기 이상인 것 중 **남는 몫이 가장 적어지는 것**(같으면
  스팟 용량이 큰 것)입니다. 큰 조각부터 차례로 고르고, 앞 조각이 잡은 몫은 다음 조각을 고를 때 뺍니다. 한 GPU를 먼저
  채워 다른 GPU는 통째로 남기려는 것입니다.
  - 감시기는 빈 스팟도 바로 올리므로(규칙 1-1), 내준 몫을 두 번 세지 않도록 같은 GPU에 같은 몫으로 `seen`이 내준
    시각 이후인 스팟 조각이 현황 파일에 있으면 그 몫은 하나씩 짝지어 뺍니다.
  - 스팟 용량(`spot_capacity`)은 그 GPU에서 스팟 전체가 쓸 수 있는 메모리입니다: 전체 - 스팟을 뺀 사용량 -
    `mem_reserve_mib`(감시기가 매 틱 계산해 현황 파일에 씀).
  - 프로그램에는 **조각을 받은 GPU만** 보이게 합니다(`CUDA_VISIBLE_DEVICES=<받은 GPU들>`, 몫이 큰 GPU부터
    `cuda:0`, `cuda:1`, ...). HAMi-core로 각 GPU의 메모리를 `그 GPU의 몫 × 그 GPU의 스팟 용량`으로 제한합니다
    (`CUDA_DEVICE_MEMORY_LIMIT_<i>`). 받지 않은 GPU는 CUDA에 보이지 않으므로 컨텍스트조차 만들 수 없습니다.
  - 같은 종류의 **나머지 GPU도 컨테이너에는 붙입니다.** cuda-checkpoint는 컨테이너에 붙은 GPU라면 프로세스의
    `CUDA_VISIBLE_DEVICES`에 없어도 그리로 옮길 수 있습니다(2026-09-27 Primary 실측). 받은 GPU 다음 index의
    `CUDA_DEVICE_MEMORY_LIMIT_<i>`는 1MiB로 둡니다(`nvidia-smi` 표시용, 2.12 규칙 6 참고).
  - 환경변수: `LABGPU_SPOT=1`, `LABGPU_SPOT_UUIDS`(붙인 GPU 전체), `LABGPU_SPOT_PIECES`(조각별 `<GPU UUID>:<몫>`을
    쉼표로 이은 것, 감시기가 자리 계산에 씀), `LABGPU_SPOT_UNIT`(기본 단위), `LABGPU_SPOT_SHARE`(받은 양 `s`).
    이전 형식(`LABGPU_SPOT_GPU` + `LABGPU_SPOT_SHARE`)으로 뜬 세션은 조각 하나(`<LABGPU_SPOT_GPU>:<s>`)로 읽습니다. HAMi-core 로그는 주인 쪽과 같이 `LIBCUDA_LOG_LEVEL=1`(1.7).
    `DeviceRequests`에는 NVML 인덱스로 넣습니다.
  - HAMi-core(`hook_path`, 기본 `<체크아웃>/.venv/lib/libvgpu.so`)가 없으면 메모리를 제한할 수 없으므로
    ERROR를 남기고 스팟 플러그인을 끕니다(스팟 자리 0). 주인 우선 원칙입니다.
- 스팟 세션의 GPU 사용량 통계는 주인 쪽 플러그인이 프로세스 단위로 그 세션에 매깁니다(1.9).
- **주인 쪽 플러그인은 둘 중 하나**입니다.
  - labgpu 종류별 슬롯(`gpu_slot_N`) 또는 `cuda_frac`: 1.13의 "GPU 대여" 표시와 스팟 세션의 프로세스 단위
    GPU 통계까지 됩니다. 확인한 조합입니다(3.2).
  - 순정 `cuda` 플러그인(`cuda.device`)을 그대로 두고 `gpu_spot_N`만 추가: 스팟 플러그인은 GPU를 차지하지
    않고 장치 key도 달라 할당이 겹치지 않으며, 감시기는 순정 플러그인의 `NVIDIA_VISIBLE_DEVICES`나
    `DeviceRequests`(인덱스)로 주인 GPU를 찾습니다(2.3). `DeviceIDs`를 인덱스로 넣는 것도 순정 플러그인의
    컨테이너 통계가 인덱스로만 장치를 찾기 때문입니다. 대신 "GPU 대여" 표시는 없고, 순정 플러그인은 스팟
    세션에 붙은 GPU 전체의 사용량을 그 세션 것으로 보고합니다. 이 조합은 아직 E2E로 확인하지 않았습니다.
- agent 설정: `[resource] allocation-order`에 스팟 key를 넣어야 하고(예: `"cuda-pro6000", "cuda-pro6000-spot", ...`),
  이미지 라벨은 key 이름 규칙(1.11) 덕분에 고칠 필요가 없습니다.

**감시기 쪽 (`labgpu.spot.placement`, `ckpt`, `daemon`)**

규칙:

1. **자리 계산과 회수는 조각 단위입니다**(사용자 결정 2026-12-12, 이전의 "스팟 세션 하나는 GPU 하나에서만" 규칙
   폐기). GPU 하나에는 그 위 스팟 조각 몫의 합이 1 이하인 만큼 조각이 여럿 돕니다. 아래 2~5의 옮기기, 멈춰 두기,
   OOM 오류는 **회수에 걸린 GPU의 조각에만** 적용하고, 같은 세션의 다른 GPU 조각은 건드리지 않습니다.
   - 조각을 옮길 때(3) 그 GPU를 쓰는 프로세스를 checkpoint 하고 device-map으로 그 GPU만 대상 GPU로 바꿉니다.
     프로세스가 세션의 다른 GPU도 쓰고 있으면 그 GPU들은 그대로 둡니다(같이 몇 초 멈춤).
   - 옮길 곳이 없으면(3-1로도 안 되면) 그 GPU를 쓰는 프로세스에 4, 5를 적용합니다. 1.5를 통째로 쓰는 프로그램처럼
     한 프로세스가 여러 GPU를 쓰면 그 프로세스 전체가 OOM 오류를 받거나 멈춰집니다. 0.5 조각 셋에서 프로세스가 GPU마다
     따로 돌면 회수된 GPU의 프로세스만 그렇게 됩니다. 프로그램이 이를 견디는지는 따지지 않습니다.
   - **구현에서 정한 것(원문이 다루지 않아 주인에게 안전한 쪽으로 고름, 2026-12-13).**
     - 한 세션에는 한 틱에 동작 하나만 냅니다. 같은 틱에 GPU 두 장이 회수되면 GPU UUID가 앞서는 쪽부터 처리하고 다음은 다음
       틱에 합니다(동작이 끝날 때까지 컨테이너가 `busy`이므로 어차피 겹치지 못합니다).
     - 조각을 옮길 곳(3, 3-1)과 되살릴 곳(5)에서 **같은 세션이 이미 조각을 가진 다른 GPU는 뺍니다.** device-map이 두 GPU를
       맞바꾸므로, 그리로 옮기면 그 GPU의 컨텍스트가 회수된 GPU로 가 버립니다.
     - 옮기려는 프로세스가 회수된 GPU 말고 **스팟을 받을 수 없는 다른 GPU도 쓰고 있으면** 옮기지 않고 그 프로세스를
       통째로 멈춰 둡니다(옮기면 그 GPU 쪽 컨텍스트가 주인 GPU에 되살아나므로). 멈춰 둔 프로세스는 `ParkedSpot.span`(그
       프로세스가 쓴 다른 GPU)이 모두 스팟을 받을 수 있게 된 뒤에야 되살립니다.
     - 멈춰 둔 기록, OOM 오류를 낸 시각은 조각(컨테이너 + 회수된 GPU) 단위입니다. OOM 오류는 그 조각의 HAMi-core 제한만
       1MiB로 낮추고 다른 조각의 제한은 그대로 둡니다.
     - 플러그인이 조각을 둘 곳이 하나도 없으면(경쟁 상태) 그 조각들은 첫 GPU에 상한 1MiB로 두며, 그 GPU의 몫은 1을 넘지
       않게 자릅니다. 감시기가 나중에 옮깁니다.
     - 조각의 기본 단위 `unit`이 0 이하, 1 초과, 0.01 단위가 아니거나 숫자가 아니면 ERROR를 남기고 1.0으로 씁니다.
     - 플러그인이 컨테이너에 `LABGPU_SPOT_CAPS`(조각별 시작 메모리 상한, MiB, `LABGPU_SPOT_PIECES`와 같은 순서)도 넣습니다.
       감시기가 쓰는 `/tmp/labgpu-spot-env`에는 `CUDA_VISIBLE_DEVICES`(받은 GPU들), `LABGPU_SPOT_GPU`(첫 GPU),
       `LABGPU_SPOT_PIECES`(조각별 몫, 감시기를 다시 띄워도 읽어 올 수 있게)가 들어갑니다.
1-1. **[2026-10-24 대체됨: 2.16.4. `pool.enabled = true`인 노드에서는 빈 스팟이 GPU 몫을 세지 않고 먼저 쓰기 시작한 스팟이 가짐. 꺼진 노드(기본)에서는 아래가 그대로 동작.]** **빈 스팟도 몫을 셉니다(사용자 결정).** 세션을 띄워만 두고 GPU 프로세스가 아직 없는 스팟도 배정받은 GPU에
   몫을 차지합니다. 그렇지 않으면 그 GPU가 비어 보여 뒤에 온 스팟이 같은 GPU에 앉고, 먼저 온 스팟이 일을 시작할 때
   합이 1을 넘어 먼저 온 쪽이 밀려납니다. 다만 빈 스팟의 몫은 돌고 있는 스팟을 먼저 센 뒤 남은 몫 안에서만 잡으므로,
   빈 스팟 때문에 돌고 있는 스팟이 옮겨지지는 않습니다. 빈 스팟 자체는 옮기거나 OOM을 내지 않습니다(프로세스가
   생기면 그때 2~5를 따릅니다). 멈춰 둔 스팟과 붙잡아 둔 스팟은 빈 스팟으로 세지 않습니다.
1-2. **빈 스팟 다시 배정(Rehome, 사용자 결정 2026-10-12).** 빈 스팟이 받은 GPU에 머물 수 없거나(그 GPU가 LENDABLE도,
   회수 조건 없는 LENT도 아님), OOM 오류(규칙 4)로 한도가 1MiB로 내려간 채 남아 있으면 다시 배정합니다.
   - 대상은 규칙 3과 같은 조건(같은 모델, 붙어 있음, 머물 수 있음, 남은 몫 ≥ 그 세션 몫, 남는 몫이 가장 적은 것)입니다.
     한도만 내려간 경우에는 원래 GPU가 머물 수 있으면 원래 GPU도 됩니다. 돌고 있는 스팟과 멈춰 둔 스팟이 먼저 자리를
     받고, 빈 스팟은 그 뒤입니다.
   - 프로세스가 없으므로 cuda-checkpoint는 쓰지 않습니다. 규칙 6과 같이 한도(대상 GPU = `몫 × 스팟 용량`, 나머지
     1MiB)와 `/tmp/labgpu-spot-env`를 다시 쓰고, 장치 파일 권한(규칙 10)을 대상 GPU로 바꾸고, 받은 GPU를 대상으로
     바꿉니다. 컨테이너 안에서 세션 사용자(`LOCAL_USER_ID:LOCAL_GROUP_ID`)로 실행합니다.
   - 대상이 없으면 기다립니다. 그동안 원래 GPU에 몫을 잡지 않고, 현황 파일에는 `parked`(빈 GPU를 기다림)로 씁니다.
   - 이것이 없으면 OOM 오류를 받고 끝난 스팟이 회수된 GPU에 1MiB로 묶여, 빈 GPU가 있어도 새 작업이 모두 1MiB만
     보았습니다(2026-10-12 Secondary). 옮기기가 실패해 OOM 오류로 넘어간 경우도 같습니다.
2. 스팟은 LENT이면서 회수 조건이 없는 GPU에만 머뭅니다. 처음에는 CUDA 기본 장치(보통 첫 GPU)에서
   시작하므로, 그 GPU가 빌려줄 수 없는 상태면 바로 옮깁니다. 한 GPU에서 몫의 합이 1을 넘으면 먼저 온 순서로
   1까지 남기고 나중에 온 쪽이 옮깁니다. 주인이 돌아오면 그 GPU의 스팟은 **세션마다 따로** 3~5를 따릅니다.
3. **옮기기(Move)**: 붙어 있는 GPU 중 같은 모델이면서 LENDABLE이거나 회수 조건 없이 LENT이고, 남은 몫이 그 세션의
   몫 이상인 GPU로 옮깁니다(남는 몫이 가장 적어지는 것, 같으면 스팟 용량이 큰 것). 이번 틱에 다른 스팟에 약속한
   몫도 뺍니다. `cuda-checkpoint --action lock → checkpoint → restore --device-map → unlock`을
   그 세션의 GPU 프로세스마다 합니다. device-map은 원래 GPU와 대상 GPU를 맞바꾸고 나머지는 그대로 둡니다.
   프로세스는 오류 없이 잠깐 멈췄다가 이어서 돕니다.
3-1. **자리 모으기(사용자 결정: 큰 요청이 기다릴 때만).** 옮겨야 하는 스팟의 몫이 들어갈 GPU가 없으면(조각난 자리에
   큰 몫이 배정된 경우, 주인 복귀로 옮길 곳이 모자란 경우), OOM 오류를 내기 전에 **한 GPU를 비워 자리를 만듭니다.**
   - 후보 GPU(같은 모델, LENDABLE이거나 회수 조건 없이 LENT. 원래 GPU도 빌려줄 수 있는 상태면 포함)마다, 그 위의 스팟을 몫이 작은 것부터
     다른 GPU(원래 GPU와 후보 제외, 3과 같은 조건, 남는 몫이 가장 적어지는 곳)로 옮긴다고 가정해 남은 몫이 그 세션의
     몫 이상이 되는지 봅니다. 옮길 스팟 수가 가장 적은 후보를 고릅니다.
   - 된다면 그 작은 스팟들을 옮기고(사유 `making room for <세션>`), 기다리는 세션은 이번 틱에는 그대로 둡니다
     (OOM 없음). 다음 틱에 자리가 난 GPU로 3에 따라 옮겨지거나, 자리가 난 곳이 원래 GPU면 그대로 머뭅니다. 후보 GPU의 자리는 그 세션 몫으로 잡아 둡니다.
   - 평소에는 모으지 않습니다. 흩어져 있어도 들어갈 자리가 있으면 그대로 둡니다. 옮겨지는 스팟은 매번 몇 초 멈추기
     때문입니다.
   - 조각난 자리에 들어온 세션은 처음에 남은 몫만큼의 메모리 상한으로 시작합니다(플러그인이 `LABGPU_SPOT_CAP`,
     MiB로 기록). 자리가 생겨 그 GPU에 머물게 되면 감시기가 상한을 `몫 × 스팟 용량`으로 올립니다(Resize,
     `set_current_device_memory_limit`).
   - 자리를 만들 수 없을 때만 4로 갑니다.
4. **옮길 GPU가 없을 때: 즉시 OOM 오류, 강제 종료 없음**(사용자 결정). `KeyboardInterrupt`(SIGINT)와 KILL은
   쓰지 않습니다. "다음 할당에서 오류가 나기를" 기다리는 방식도 쓰지 않습니다(안정 상태의 학습은 새 할당을
   하지 않아 오류가 늦거나 안 나고, 그동안 주인이 OOM으로 죽을 수 있음).
   - **프로세스마다** 따로 판단합니다. 처리기가 없는 프로세스는 바로 멈춰 두고(5), 처리기가 있는 프로세스는
     아래처럼 OOM 오류를 받습니다. 한 세션에 둘이 섞여 있어도 처리기가 있는 프로세스는 저장할 기회를 잃지 않습니다.
   - 프로그램이 OOM 신호(`SIGRTMIN+10` = 44) 처리기를 걸어 두었으면(`/proc/<pid>/status`의 `SigCgt` 비트 43):
     컨테이너 안에서 세션 사용자로 HAMi-core 제한을 붙은 GPU 모두 1MiB로 낮추고(`set_current_device_memory_limit`,
     이후 할당도 실패), `/tmp/labgpu-spot-evicted`에 사유를 쓰고, 신호를 보냅니다. 처리기가 메인 스레드에서 즉시
     `torch.OutOfMemoryError`를 냅니다(실측 0.46초). `oom_grace_seconds` 뒤에도 그 GPU에 남아 있으면(오류를 잡고
     계속 도는 경우) 5로 멈춰 둡니다. 주인의 GPU를 붙잡고 있는 상태가 남지 않게 하려는 것입니다. 기본 60초(저장할 시간).
   - 처리기가 없으면(파이썬이 아님, `python -S`/`-I`, 이미지 설정으로 가려짐 등) 오류를 내지 않고 바로 5로 멈춰 둡니다.
     한 세션이 여러 번에 나뉘어 멈춰 지면 멈춘 프로세스들을 한 기록으로 모으고, 모두 GPU에서 빠진 뒤 함께 되살립니다.
   - 처리기는 스팟 플러그인이 넣는 `sitecustomize.py`가 겁니다(`/opt/labgpu/python`을 읽기 전용으로 붙이고
     `PYTHONPATH`에 둠, 신호 번호는 `LABGPU_SPOT_OOM_SIGNAL`). 이미지 자체의 `sitecustomize`도 이어서 불러옵니다.
     `SIGUSR1/2`는 쓰지 않습니다. HAMi-core가 CUDA 초기화 때 SIGUSR1을 가져가 파이썬 처리기를 덮어씁니다.
     `uv run`도 `PYTHONPATH`를 넘기므로 동작합니다(2026-09-27 Primary). 이미지나 사용자가 `PYTHONPATH`를 따로 쓰면
     컨테이너 설정이 이미지 값을 덮어쓰므로, 필요하면 사용자가 뒤에 붙여 써야 합니다.
5. **멈춰 두기(Park)**: lock과 checkpoint만 합니다. GPU 메모리는 바로 비워지고 프로세스는 CUDA 호출에서
   기다립니다. 매 틱 그 세션의 몫이 들어갈 GPU(3과 같은 조건)를 찾고, 원래 GPU가 다시 비면 그 자리도 됩니다(Restore). 멈춰 둔 스팟은 새로 옮겨야
   하는 스팟보다 먼저 자리를 받습니다. 빈 GPU가 생길 때까지 **기한 없이** 기다립니다.
5-1. **멈춰 둔 사이에 끝난 프로세스.** 멈춰 둔 동안 프로세스 일부가 끝날 수 있습니다(작업 큐가 끝냄, 사용자가 끝냄 등).
   감시기는 매 틱 되살리기를 정하기 전에, 멈춰 둔 기록(`held` 포함)의 프로세스마다 `/proc/<pid>/cgroup`을 읽어
   아직 있고 그 컨테이너 소속인지 봅니다. 없거나(끝남) 다른 컨테이너 소속이면(번호 재사용) 기록에서 빼고, 남은
   프로세스만 되살립니다. 모두 빠지면 기록을 지웁니다(세션은 GPU 프로세스가 없는 스팟으로 돌아갑니다). 읽을 수 없는
   다른 이유(권한 등)면 확실하지 않으므로 그대로 둡니다. 이것이 없으면 끝난 번호에서 되살리기가 매번 실패해, 빈 GPU가
   있어도 남은 프로세스가 영원히 멈춰 있었습니다(2026-10-12 Secondary).
6. **옮기거나 되살린 뒤.** 컨테이너 환경변수(`CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_MEMORY_LIMIT_*`)는 처음 값 그대로라,
   그대로 두면 새로 뜨는 프로그램이 **주인에게 돌아간 원래 GPU**를 봅니다. 그래서:
   - HAMi-core 공유 제한은 처음 순서(`cuda:0`, `cuda:1`, ...)를 그대로 두고, 옮긴 조각의 index만 `그 조각 몫 × 새 GPU의
     스팟 용량`(MiB 단위)으로 바꿉니다. 나머지 index = 1MiB. 옮겨 간 프로세스도 device-map으로 같은 index가 새 GPU입니다.
   - `/tmp/labgpu-spot-env`에 `CUDA_VISIBLE_DEVICES=<지금 받은 GPU들>`와 위 제한을 씁니다(세션 사용자 소유). 새 파이썬
     프로그램은 `sitecustomize`가, 새 셸은 `/etc/profile.d/labgpu-spot.sh`(읽기 전용 마운트, 비대화형 bash는 `BASH_ENV`)가
     CUDA가 시작되기 전에 이 값을 가져가 지금 받은 GPU들만 봅니다.
   - 이미 떠 있던 셸이나 이 파일을 거치지 않는 프로그램은 처음 GPU를 봅니다. 그런 프로그램이 원래 GPU를 쓰면
     감시기는 스팟이 GPU 두 장에 걸친 것으로 보고 규칙 8(OOM 오류)을 적용합니다.
   - **컨테이너 안 `nvidia-smi` 표시와 host pid.** 원본 HAMi-core는 `CUDA_VISIBLE_DEVICES` 항목을 숫자로만 읽어,
     우리가 넣는 GPU UUID는 모두 0번이 됩니다. `nvidia-smi` 같은 NVML 전용 프로그램은 이 매핑을 아예 쓰지 않습니다.
     그래서 지금 GPU가 PCI 순서의 첫째가 아니면 제한과 사용량이 엉뚱한 GPU에 표시되고, 옮긴 뒤 새 프로세스마다
     `host pid is error`가 났습니다(2026-09-27 Primary 실측). `scripts/hami-core-labgpu.patch`(사용자 결정)가 이를 고칩니다:
     UUID를 NVML index로 매핑하고, NVML 전용 프로그램에도 같은 매핑을 적용하며, 스팟 컨테이너(`LABGPU_SPOT=1`)에서
     받지 않은 GPU는 메모리를 1MiB로 보여 줍니다. `scripts/install_hami_core.sh`가 빌드 전에 적용합니다.
7. cuda-checkpoint가 없거나 드라이버가 580 미만이면 시작할 때 ERROR를 남기고, 옮기거나 멈춰 둘 수 없으므로
   4의 OOM 오류만 냅니다(`oom_grace_seconds`마다 다시). 처리기가 없거나 오류를 잡고 계속 돌면 주인 GPU를 함께
   쓰게 되므로, cuda-checkpoint가 동작하는 노드에서만 스팟을 켜는 것이 맞습니다. 이동이 실패하면 OOM 오류를 냅니다.
8. [2026-12-12 폐기] 이전 규칙 "GPU를 둘 이상 쓰는 스팟 세션에는 OOM 오류"는 조각을 받은 GPU 안에서는 적용하지
   않습니다. 받지 않은 GPU를 쓰면 규칙 10을 따릅니다.
9. 세션 자체는 끝내지 않습니다. 다시 GPU를 쓰기 시작하면 규칙 2에 따라 빈 GPU로 배치됩니다.
10. **스팟 쪽은 믿지 않습니다**(사용자 결정: 사용자는 믿어도 그 사용자의 AI 에이전트는 믿지 못함).
    - 감시기는 세션마다 **받은 GPU들**(조각별)을 기억합니다(처음은 플러그인이 넣은 `LABGPU_SPOT_PIECES`, 조각을 옮기거나
      되살리면 그 조각의 GPU만 바꿈).
      스팟 프로세스가 그 밖의 GPU(주인 GPU든 빈 GPU든)에서 보이면, 유예 없이 그 프로세스들만 곧바로 멈춰 두고
      **자동으로 되살리지 않습니다**(`held`, 현황 파일과 `labgpu-spot status`에 표시). 강제 종료는 하지 않습니다.
    - **장치 파일 권한으로 막습니다**(사용자 결정). 감시기는 스팟 컨테이너를 처음 보자마자 `docker exec -u root`로
      받은 GPU들의 `/dev/nvidia<minor>`만 `666`, 나머지 붙은 GPU는 `000`으로 바꿉니다(minor는 호스트
      `/proc/driver/nvidia/gpus/<PCI>/information`의 `Device Minor`). 그래서 `CUDA_VISIBLE_DEVICES`를 바꿔도 다른 GPU를
      열 수 없습니다. 옮길 때만 대상 GPU를 잠깐 열고(`666`), 옮긴 뒤 원래 GPU를 닫습니다(`000`). 이동이 실패하면 대상을
      다시 닫습니다.
    - 스팟 세션 사용자는 컨테이너 안에서 `sudo`를 쓸 수 있으므로 권한을 되돌릴 수 있습니다(알고 받아들인 한계).
      그렇게 다른 GPU를 쓰면 위의 `held` 규칙이 감시 주기 안에 잡습니다.
    - **cuda-checkpoint가 일하는 동안(옮기기, 멈춰 두기, 되살리기)은 붙은 장치를 모두 엽니다.** 세션 사용자로 실행하면
      파일 권한을 따르는데, 체크포인트 때는 프로세스가 거쳐 간 GPU가, 되살릴 때는 원래 GPU와 대상 GPU가 모두 열려 있어야
      합니다(닫혀 있으면 `invalid argument`, `operation not supported`. 2026-09-27 Primary 실측). 끝나면 성공이든 실패든
      지금 쓰는 GPU 하나만 남기고 닫습니다. 이 몇 초 동안 생기는 틈은 `held` 규칙이 보완합니다.
    - 멈춰 둔 세션은 GPU가 없으므로 붙은 장치를 **모두** 닫습니다(멈춰 두는 작업 안에서 바로). `held`로 잡은 뒤에는
      권한을 다시 적용합니다.
    - 멈춰 둔 프로세스가 모두 끝나서 기록(`_prune_parked`)이 지워진 세션은 GPU를 기다리는 상태(현황에는 계속 `parked`)입니다.
      GPU가 없는 것은 멈춰 둔 세션과 같으므로, 예전에 받은 GPU(이미 주인에게 돌려줬을 수 있음)를 다시 열지 않고 붙은
      장치를 **모두** 닫아 둡니다. 옮겨 앉힐 때(`Rehome`)에만 대상 GPU 하나를 엽니다. 처음 보는 세션이 아직 쉬는 GPU를
      못 받은 채 기다리는 경우는 받은 GPU 하나가 열린 채로 둡니다.
    - **기록이 없어도 열지 않는 경우(감시기 재시작 대비).** GPU 프로세스가 없고 `held`도 아닌 세션은, 받은 GPU의 지금 판정이
      `BUSY`, `RECLAIMING`, `UNKNOWN`이거나 `must_reclaim`이거나 판정이 없으면 장치를 모두 닫습니다. 판정이 `IDLE`,
      `LENDABLE`, `LENT`가 되면(또는 `Rehome`, `Restore`, `Move`로 자리가 정해지면) 그 GPU 하나를 엽니다.
    - 컨테이너 안의 제한(HAMi-core, 환경변수, `sitecustomize`)은 보안 경계가 아닙니다. 컨테이너 안 프로그램이
      `CUDA_VISIBLE_DEVICES`를 바꾸면 다른 GPU가 HAMi-core의 index 0이 되어 큰 제한을 받고(2026-09-27 Primary 실측:
      빌리지 않은 GPU에 10GB 할당 성공), 공유 제한 파일도 세션 사용자 소유라 고칠 수 있습니다. 믿을 수 있는 경계는
      컨테이너에 붙은 장치와 호스트의 감시기뿐입니다.
    - 감시 주기(`poll_interval`) 사이에 잠깐 떴다 사라지는 프로세스는 잡지 못합니다.

프로그램 쪽 권장: `torch.OutOfMemoryError`를 잡았을 때 `/tmp/labgpu-spot-evicted`가 있으면 GPU를 회수당한
것이므로 체크포인트를 저장하고 끝냅니다. 옮기기와 멈춰 두기는 프로그램이 알아챌 필요가 없습니다.


### 2.13 감시기 실행 위치

감시기는 별도 서비스가 아니라 **Backend.AI agent 프로세스 안의 백그라운드 스레드**로 돕니다.

- **이 노드에 자기 GPU 종류가 있는** `gpu_spot_N` 가운데 처음 초기화되는 플러그인이 띄우고(`BackgroundMonitor`),
  같은 프로세스의 다른 스팟 플러그인은 그것을 그대로 씁니다. 모든 노드가 `gpu_spot_1..4`를 다 올리므로, 이 노드에
  맞는 GPU가 없는 플러그인은 감시기를 띄우지도, 풀 설정(2.16.1)을 읽지도 않습니다(2026-12-13 사용자 결정. 그 전에는
  Console이 `gpu_spot_1`(Primary PRO 6000)의 감시기·풀 설정으로 돌았습니다). 띄운 플러그인의 `cleanup`(agent 종료) 때 멈춥니다. 진행 중인 이동은 끝낸 뒤 멈춥니다.
- agent가 root로 돌기 때문에 cuda-checkpoint, 다른 사용자 프로세스에 대한 시그널, `/proc` 읽기가 그대로 됩니다.
- 설정은 그 스팟 플러그인의 etcd `monitor/…`(2.2)에서 읽습니다.
- **agent는 root가 아닐 수 있습니다**(연구실은 `dolab` 계정 + Docker 그룹). 그래서 감시기는 agent처럼 모든 조작을
  Docker 데몬을 거쳐 합니다. 다른 사용자의 호스트 프로세스를 직접 건드리지 않습니다.
  - 스팟 플러그인이 `cuda-checkpoint`(기본 `<체크아웃>/.venv/bin/cuda-checkpoint`, `monitor/spot/cuda_checkpoint`로
    변경)를 스팟 컨테이너의 `/opt/labgpu/cuda-checkpoint`에 **읽기 전용**으로 붙입니다(agent 마운트, 항상 읽기 전용).
  - 옮기기·멈춰 두기·되살리기: `docker exec -u <uid:gid> <컨테이너> env -u LD_PRELOAD -u CUDA_VISIBLE_DEVICES
    /opt/labgpu/cuda-checkpoint --action … --pid <컨테이너 안 PID>`. 컨테이너 안 PID(`NSpid` 마지막 값)와
    uid·gid는 호스트 `/proc/<pid>/status`에서 읽습니다(누구나 읽을 수 있음).
  - **대상 프로세스의 주인 계정으로 실행합니다(root 아님).** Backend.AI는 HAMi-core를 컨테이너의
    `/etc/ld.so.preload`에도 넣어서 `LD_PRELOAD`를 지워도 cuda-checkpoint에 HAMi-core가 올라옵니다. 이때
    HAMi-core가 세션 사용자 소유의 공유 파일(`/tmp/labgpu-vgpu.cache`)을 열어야 하는데 root로는 `EACCES`로
    실패합니다(2026-09-27 Primary에서 확인). 주인 계정은 자기 프로세스를 체크포인트하고 시그널을 보낼 수 있습니다.
  - 내보내기: 같은 주인 계정으로 `sh -c`를 실행해 `/tmp/labgpu-spot-evicted`를 쓰고 `kill -s INT`만 보냅니다.
    표시 파일도 주인 소유라 프로그램이 읽고 지울 수 있습니다.
  - 관찰(NVML, `/proc/<pid>/cgroup`, `docker inspect`)은 일반 계정으로 됩니다.
  - 스팟 사용자도 그 도구를 실행할 수 있지만, 자기 컨테이너 안 프로세스에만 쓸 수 있습니다.
- 상태 파일(`status.json`, `parked.json`)은 Backend.AI 관례대로 agent의 `[agent] var-base-path` 아래 `labgpu/`에
  둡니다. agent가 자기 상태를 두는 곳이라, agent를 어느 계정으로 돌리든 쓸 수 있습니다.
  `monitor_enabled = "false"`면 띄우지 않습니다(현황 파일이 오래되어 스팟 자리가 0이 됩니다).
- agent를 재시작하는 동안에는 감시가 멈춥니다. 멈춰 둔 스팟 목록은 `parked.json`으로 이어 받습니다(2.10).
- 감시기를 띄우지 못하면 ERROR를 남기고, 현황 파일이 없으니 스팟 자리는 0입니다.

### 2.14 스팟 세션 상태 통계

스팟 세션 사용자도 자기 GPU가 회수되었는지 알 수 있도록(사용자 결정 2026-10-12), 스팟 플러그인이 자기 종류의
스팟 세션(컨테이너 환경변수 `LABGPU_SPOT_UUIDS`에 이 플러그인의 GPU가 있는 것)마다 통계 두 개를 보고합니다.

| 통계 | current | capacity |
|---|---|---|
| `<key>_spot_state` | 상태 번호: 1 `running`, 2 `idle`, 4 `parked`, 8 `held`, 16 `oom` (2.9.1 `spot_sessions`) | 항상 1 |
| `<key>_spot_since` | 그 상태가 된 시각(유닉스 초), 없으면 0 | 항상 1 |

- capacity를 1로 두는 이유는 1.13과 같습니다(에이전트 재시작 뒤 겹친 값을 화면이 나눠 되살림). 재시작 직후 몇 분은
  옛 값과 새 값이 섞일 수 있습니다. 번호를 2의 거듭제곱으로 둔 것은 서로 다른 두 값의 평균이 어떤 상태 번호도 되지
  않게 하려는 것입니다. 나눈 값이 상태 번호가 아니면 화면은 상태를 모르는 것으로 보고 줄을 숨깁니다.
- 현황 파일이 없거나 오래됐으면, 또는 감시기가 그 세션을 아직 모르면 보고하지 않습니다(1.13과 같은 이유).
- 스팟 세션의 GPU 사용량 통계는 지금처럼 주인 쪽 플러그인이 냅니다(1.9). 스팟 플러그인은 이 두 통계만 냅니다.

### 2.15 세션 안 프로그램에 알리는 스팟 상태 파일과 재개 신호

세션 안 프로그램이 "GPU가 회수되었다", "다시 GPU를 쓸 수 있다"를 직접 알 수 있게 합니다(사용자 결정 2026-10-17).
2.14 통계는 Backend.AI API를 거쳐야 하고 갱신이 늦어서, 프로그램이 기다리기에는 맞지 않습니다.

- **상태 파일:** 감시기가 스팟 세션마다 `/home/config/labgpu-spot-state`(컨테이너 안 경로, 환경변수
  `LABGPU_SPOT_STATE_FILE`)에 지금 상태를 씁니다.
  - 내용은 한 줄 JSON입니다: `{"state": "<상태>", "gpu": "<GPU UUID 또는 null>", "since": <유닉스 초 또는 null>,
    "updated_at": <유닉스 초>}`. 상태 이름은 2.9.1 `spot_sessions`, 2.14와 같습니다(`running`, `idle`, `parked`,
    `held`, `oom`).
  - 상태가 바뀔 때마다, 그리고 감시기가 그 세션을 처음 볼 때 씁니다. 같은 폴더의 임시 파일에 쓴 뒤 이름을 바꿔
    넣으므로 읽는 쪽이 반쯤 쓴 내용을 보지 않습니다. 이름을 바꿔 넣기 때문에 inotify는 파일이 아니라
    `/home/config` 폴더를 지켜봐야 합니다(`IN_MOVED_TO`).
  - 위치: agent가 커널마다 만들어 컨테이너에 읽기 전용으로 붙이는 설정 폴더(`/home/config`)입니다. 호스트 쪽 경로는
    컨테이너의 마운트 정보(`docker inspect`)에서 찾습니다. 감시기는 agent 안에서 agent 계정으로 돌고 이 폴더도
    agent가 만든 것이라 쓸 수 있고, 세션 사용자는 읽기만 할 수 있습니다.
  - 마운트 정보에 `/home/config`가 없으면 쓰지 않습니다. 쓰기에 실패하면 WARNING을 남기고 다음 상태 변화 때 다시
    씁니다.
- **재개 신호:** 세션의 상태가 `parked`, `held`, `oom` 중 하나에서 `idle` 또는 `running`으로 바뀌면, 감시기가
  컨테이너 안에서 세션 사용자로 재개 신호(`SIGRTMIN+11` = 45, 환경변수 `LABGPU_SPOT_RESUME_SIGNAL`)를 보냅니다.
  - **그 신호에 처리기를 건 프로세스에만** 보냅니다(`/proc/<pid>/status`의 `SigCgt` 비트 44). 처리기가 없는
    프로그램은 기본 동작으로 끝날 수 있기 때문입니다. 회수 신호(규칙 4, 신호 44)와 같은 방식입니다.
  - `SIGUSR1/2`는 쓰지 않습니다(규칙 4와 같은 이유: HAMi-core가 SIGUSR1을 가져감).
  - 쓰는 예: 회수 신호를 받아 체크포인트를 저장하고 GPU를 모두 놓은 프로그램은, 세션이 `parked`(빈 GPU를 기다림)가
    됩니다. 감시기가 빈 GPU를 배정하면 `idle`이 되고, 이때 재개 신호를 받아 학습을 다시 시작합니다. 얼려 두었다가
    되살린 프로그램(`parked` → `running`)은 원래 자리에서 그대로 이어지므로 따로 할 일이 없습니다.
  - 보내기에 실패하면 WARNING만 남깁니다. 상태 파일이 기준이므로, 신호를 놓친 프로그램도 파일로 알 수 있습니다.

### 2.16 스팟 공유 풀: CPU·RAM 풀과 GPU 먼저 쓰는 쪽 우선

스팟 자원 정책입니다(사용자 결정 2026-10-24). **이 절이 2.12의 "빈 스팟도 GPU 몫을 셉니다"(규칙 1-1)를 대체합니다.**
**구현 상태(2026-10-24 승인):** GPU 먼저 쓰는 쪽 우선(2.16.4), 정리하지 않음, 허용 세션 수와 슬롯 보고(2.16.5), 풀 설정 검증과 현황 필드,
메모리 바닥은 구현했습니다. **CPU·RAM 런타임 공유(2.16.2)와 코어 쪽 초과 배정(2.16.3)은 사용자 승인(2026-10-24)으로
Backend.AI 포크(`bai/`, 브랜치 `develop`)에 코어 변경으로 구현했습니다(2.16.3의 "코어 변경" 소절). 기본 꺼짐이고 설정 키로 켭니다. 단위 테스트만
통과했고 실기는 UNVERIFIED입니다.** 플러그인의 `pool.cpu_cores`, `pool.mem_gib`는 여전히 명목값이며 강제는 코어 쪽 `spot-overcommit-factor`와
`spot.slice`(아래)가 합니다. 풀 동작 전체는 노드마다 `pool.enabled`(기본 꺼짐)로 켜고, 꺼져 있으면 2.12 그대로입니다.
etcd 설정은 agent 시작 때 한 번 읽으므로(`config_watch_enabled = False`, 다른 감시기 키와 같음) 켜고 끄는 데 agent 재시작이 필요합니다.
`monitor/pool/*`는 노드의 모든 `gpu_spot_N`에 같은 값으로 넣습니다(감시기는 처음 뜬 플러그인의 설정을 읽고, 각 플러그인은 자기 설정으로 슬롯을 보고).

**원칙(사용자 결정 원문 요지).** 스팟에 내줄 CPU와 RAM은 프리셋에 맞춰 따로 떼어 **풀(pool)** 로 두고, 스팟 세션은 그
자원을 **함께 나눠 씁니다.** 풀 크기를 넘어서도 스팟 세션을 만들 수 있습니다(초과 배정, overcommit). GPU는 몫을
미리 잡아 두지 않고 **먼저 쓰기 시작한 스팟 세션이 먼저 가집니다.** 다만 **GPU를 쓰지 않는 스팟 세션은 어떤 경우에도
감시기가 정리하거나 내보내지 않습니다**(위험하기 때문. 그래서 자원을 공유하게 한 것).

#### 2.16.1 CPU·RAM 풀

- **노드마다 풀 하나**입니다. 크기는 설정으로 정하며, 소유자(주인) 세션이 쓰는 몫과 **섞이지 않습니다.**
  풀은 노드 CPU·RAM 가운데 소유자 몫을 먼저 빼고 남기는 것이 아니라, **스팟 몫을 먼저 떼어 두는 것**입니다. 그래서 풀이
  아무리 붐벼도 소유자 세션이 쓸 CPU·RAM은 줄지 않습니다(주인 우선, AGENTS.md 원칙 1).
- 설정 키(etcd, 스팟 플러그인 설정 아래 `monitor/pool/<키>`, 2.2와 같은 방식. 값은 문자열). **그 노드에 GPU가 있는 종류의
  플러그인 값만 씁니다**(2.13). 같은 노드의 여러 종류에는 같은 값을 둡니다:

```toml
[pool]
enabled = false              # false면 이 절의 풀 동작 전체를 끔(지금 동작 그대로). 기본 false (승인 전)
cpu_cores = 8                # 풀의 CPU 코어 수(명목 크기). preset_name을 쓰면 무시
mem_gib = 32                 # 풀의 RAM(GiB, 명목 크기). preset_name을 쓰면 무시
preset_name = ""             # Backend.AI 자원 프리셋 이름. 있으면 그 프리셋의 cpu·mem을 풀 크기로 삼음
overcommit_max_sessions = 16 # 풀을 나눠 쓰는 스팟 세션 수 상한(0이면 상한 없음). 폭주 방지
mem_floor_gib = 8            # 노드 MemAvailable이 이 값 밑으로 떨어지면 스팟 쪽 메모리 압박 대응(2.16.3)
```

  - `preset_name`은 매니저에 있는 프리셋이라 플러그인이 읽을 수 없습니다. 설정하면 ERROR를 남기고 풀을 끕니다(`cpu_cores`, `mem_gib`를 쓰세요).
  - 풀 크기는 노드가 가진 값을 넘을 수 없습니다. 넘으면 노드 값으로 줄이고 WARNING을 남깁니다.
  - 값을 읽을 수 없거나 이상하면 **풀을 만들지 않고**(`enabled=false`와 같은 동작) ERROR를 남깁니다(실패해도 안전한 쪽).
  - 운영자가 코드 재시작 없이 키 하나로 끌 수 있어야 합니다(AGENTS.md 원칙 5). `enabled`가 그 키입니다.
- **초과 배정(overcommit).** 스팟 세션 하나가 요청하는 CPU·RAM 합이 풀 크기를 넘어도 만들 수 있습니다. 풀 크기는 "명목"
  크기이고, 상한이 아니라 **나눠 쓰는 기준**입니다.

#### 2.16.2 런타임에서 나눠 쓰는 방식

| 자원 | 방식 | 공개 확장점으로 가능한가 |
|---|---|---|
| CPU | 스팟 컨테이너를 풀 전용 상위 cgroup 하나 아래 두고(`cpu.max`로 풀 크기만큼 총량 제한), 세션마다 `cpu.weight`(요청 코어 수에 비례)로 나눔. 소유자 cgroup 쪽 weight는 건드리지 않으므로 스팟이 아무리 붐벼도 소유자는 자기 몫 아래로 줄지 않음 | UNVERIFIED. 컨테이너 `HostConfig`(`CgroupParent`, `CpuShares`)는 플러그인의 `generate_docker_args`로 넣을 수 있으나, 코어 CPU 플러그인이 세션마다 코어를 **따로 고정(cpuset)** 하면 코어를 나눠 쓰지 못함(4절) |
| RAM | 세션마다 **소프트 한도**(`MemoryReservation`)만 요청값으로 두고 하드 한도(`Memory`)는 풀 상위 cgroup(`memory.max` = 풀 크기 + 여유)에 둠. 스팟 컨테이너는 `OomScoreAdj` 최대(1000 근처)로 두어 노드 메모리가 모자랄 때 **스팟이 먼저 OOM으로 죽음** | `OomScoreAdj`, `MemoryReservation`, `CgroupParent`는 `HostConfig` 값이라 플러그인 도커 인자로 시도 가능, UNVERIFIED. 소유자 세션의 `oom_score_adj`는 건드리지 않음 |
| 소유자 RAM을 빼앗지 않음 | 풀 상위 cgroup의 `memory.max`가 소유자 몫을 침범하지 않게 설정 합산이 노드 RAM - 소유자 몫 이하여야 함. 노드 `MemAvailable < mem_floor_gib`이면 스팟 쪽만 압박(아래 2.16.3) | 풀 크기 검증은 플러그인에서 가능 |

- RAM 초과 배정은 **가장 위험한 부분**입니다. 스팟이 풀을 넘어 쓰면 풀의 `memory.max`에서 스팟끼리 OOM이 나며, 이는 "GPU를
  쓰지 않는 스팟은 정리하지 않는다"는 원칙과 부딪힙니다(아래 2.16.4와 4절). 스팟이 죽는 것은 감시기가 내보내는 것이 아니라
  커널 OOM이며, 그 손실은 스팟 사용자가 감수합니다. 소유자의 RAM을 줄이는 방향의 동작은 어떤 경우에도 하지 않습니다.
- 소유자 세션이 풀 자원에 영향을 받지 않는 것이 기준입니다. 소유자 CPU 사용량 판정(2.4 규칙 3)은 스팟 컨테이너를
  이미 소유자로 세지 않으므로 그대로 둡니다.

#### 2.16.3 코어(스케줄러) 쪽 문제와 플러그인으로 할 수 있는 것

매니저는 세션을 만들 때 `cpu`·`mem` 슬롯을 노드 용량에서 **예약**합니다. 초과 배정은 "스팟 세션의 cpu·mem 슬롯이 노드
용량에서 빠지지 않거나, 별도 풀에서 빠져야" 가능합니다. 이는 플러그인만으로는 닿지 않을 수 있습니다.

- **플러그인(공개 확장점)으로 되는 것:** 스팟 슬롯(`<key>.shares`)의 `available_slots`를 풀 상태에 맞춰 보고하기(자리 수는
  GPU 장수가 아니라 2.16.5의 허용 세션 수), 도커 인자(`CgroupParent`, `MemoryReservation`, `OomScoreAdj`, `CpuShares`),
  환경변수, 감시기가 호스트에서 cgroup 값을 읽고 쓰기(Docker 데몬을 거쳐서만, 2.13).
- **코어 변경이 필요할 수 있는 것(4절):** 스팟 세션의 cpu·mem 슬롯을 노드 용량에서 빼지 않기, 또는 풀 용량을 따로 두고
  거기서 빼기. 세션마다 CPU 코어를 따로 고정하는 코어 CPU 플러그인의 동작 바꾸기. 풀을 넘는 요청을 매니저가 PENDING으로
  보내지 않게 하기. 우회안으로 **노드에 agent를 하나 더 띄워(스팟 전용 agent)** 그 agent의 `[resource] reserved-cpu`,
  `reserved-mem`과 자원 그룹으로 풀을 만드는 방법이 있으나, 같은 노드의 자원을 두 agent가 따로 세므로 소유자 몫과의
  합 검증이 설정에만 맡겨지고, 초과 배정은 여전히 안 됩니다. 어느 쪽도 이 절에서 결정하지 않습니다.
- 원래는 코어를 패치하지 않는 방침이었으나, 사용자가 2026-10-24에 코어 수정을 승인해 아래 "코어 변경"을 넣었습니다(AGENTS.md의 코어 불가 원칙에 대한 명시적 예외, 세션 공유 코어 변경과 같은 방식).

##### 코어 변경 (포크 `bai/`, 커밋 `feat(lab): Serve spot sessions' cpu and mem from a shared overcommitted pool`)

스팟 세션 = 요청 슬롯 중 이름이 `spot-slot-suffix`로 끝나고 양수인 것이 하나라도 있는 커널. 접미사가 비어 있으면(기본) 아무것도 바뀌지 않습니다.

| 위치 | 동작 |
|---|---|
| 매니저 스케줄러 (`PlacementPlan.from_items/from_placement`, `ResourceRequirements.without_spot_pooled_slots`) | 스팟 커널의 `cpu`, `mem`을 `ResourceTrackerFilter`와 `AgentStateTracker`가 보는 요청에서 뺌. 노드에 빈 CPU·RAM이 없어도 배치됨. 키페어/프로젝트 쿼터와 WebUI 표시는 `requested`를 그대로 써서 변하지 않음 |
| 매니저 DB (`_reserve_kernel_resources`, `_prereserve_kernel_resources`, `_allocate_kernel_resources`) | 스팟 커널은 `agent_resources`의 `cpu`, `mem`에 `reserved`/`prereserved`/`used`를 더하지 않음(행의 보유량 0, `requested` 유지). 해제 경로는 행의 보유량만 빼므로 0을 뺌 |
| agent 장치 할당 (`resources.allocate`, `ComputerContext.spot_alloc_map`) | 스팟 커널의 cpu·mem은 노드 용량의 `spot-overcommit-factor`배인 별도 할당 맵에서 잡음. `resource_spec.allocations` 모양은 그대로(실제 요청량)라 occupied_slots, 통계, 복원 경로가 그대로 동작. 해제와 복원은 컨테이너 라벨 `ai.backend.spot=1`로 맞는 맵을 고름 |
| agent 컨테이너 (`agent/spot.py`, `docker/agent.py`) | 스팟이면 `Cpus`, `CpusetCpus`, `Memory`, `MemorySwap` 제거, `CpuShares` = 코어 수 x 1024, `MemoryReservation` = 요청 mem, `OomScoreAdj` = 1000, `CgroupParent` = `spot-cgroup-parent`(비어 있으면 설정 안 함), 라벨 `ai.backend.spot=1`. 소유자 컨테이너는 변하지 않음 |

설정 키(모두 기본 꺼짐 또는 안전한 값):

| 파일 | 키 | 기본 | 설명 |
|---|---|---|---|
| 매니저 `manager.toml` | `[session] spot-slot-suffix` | `""` | 예 `"-spot.shares"`. 스케줄러와 DB 쪽 동작을 켬. 매니저 재시작 필요 |
| agent `agent.toml` | `[resource] spot-slot-suffix` | `""` | 매니저와 같은 값. agent 쪽 동작을 켬. agent 재시작 필요 |
| agent `agent.toml` | `[resource] spot-overcommit-factor` | `4` | 스팟이 장부에서 잡을 수 있는 CPU(코어당)·RAM 배수 |
| agent `agent.toml` | `[resource] spot-cgroup-parent` | `""` | 스팟 컨테이너의 Docker `CgroupParent`. 예 `"spot.slice"` |

알려진 한계와 주의:
- 한 노드에서 `spot-slot-suffix`를 켜기 전에 이미 떠 있던 컨테이너는 라벨이 없어 소유자 맵으로 복원됩니다(켠 뒤 만든 스팟부터 적용).
- 하드 메모리 한도가 없어 스팟이 메모리를 많이 쓰면 상위 cgroup `MemoryMax` 또는 노드 OOM(스팟이 `OomScoreAdj` 1000이라 먼저 죽음)에 의존합니다. 스왑을 막으려면 `spot.slice`에 `MemorySwapMax=0`을 둡니다(아래).
- 스팟 세션 수 한도는 여전히 2.16.5(`overcommit_max_sessions`)이고, cpu·mem 슬롯은 더 이상 막지 않습니다.
- `agent_resources`의 cpu·mem은 소유자만 반영하므로 WebUI 자원 그룹 현황 합계에 스팟 CPU·RAM은 들어가지 않습니다(요청값은 세션 상세에 보임).

##### 스팟 풀 상위 cgroup (systemd slice) 수동 설정

노드마다 한 번. 값은 노드에 맞게 바꿉니다(풀 크기 = 스팟에 내줄 몫).

```bash
sudo tee /etc/systemd/system/spot.slice >/dev/null <<'UNIT'
[Unit]
Description=Backend.AI spot pool (shared CPU/RAM for spot sessions)

[Slice]
# 소유자보다 항상 낮은 우선순위: 기본 100, 스팟은 10
CPUWeight=10
# 풀이 쓸 수 있는 최대 CPU(코어 수 x 100%)와 RAM
CPUQuota=800%
MemoryHigh=30G
MemoryMax=32G
MemorySwapMax=0
UNIT
sudo systemctl daemon-reload
sudo systemctl start spot.slice
systemctl status spot.slice --no-pager
```

켜는 순서: (1) 위 slice 생성, (2) `manager.toml`에 `[session] spot-slot-suffix = "-spot.shares"`, (3) `agent.toml`의 `[resource]`에 `spot-slot-suffix = "-spot.shares"`, `spot-overcommit-factor = 4`, `spot-cgroup-parent = "spot.slice"`, (4) manager와 agent 재시작, (5) 새 스팟 세션을 만들어 `docker inspect`로 `CpuShares`, `MemoryReservation`, `OomScoreAdj`, `CgroupParent`, 라벨 `ai.backend.spot`을 확인. 끄려면 두 접미사를 비우고 재시작(이미 떠 있는 스팟은 라벨이 남아 계속 스팟 맵으로 복원됨).

#### 2.16.4 GPU: 몫을 미리 잡지 않고 먼저 쓰는 쪽이 가짐

2.12는 세션을 만들 때 GPU 한 장의 몫 `s`를 잡고, 빈 스팟도 그 몫을 셉니다(규칙 1-1). 새 정책에서는 다음과 같이 바뀝니다.

- **만들 때 GPU 몫을 예약하지 않습니다.** 스팟 세션은 GPU를 쓰지 않는 상태로 시작합니다(`idle`). 빈 스팟은 몫을 세지 않습니다
  (규칙 1-1 대체). 플러그인은 세션에 GPU 한 장을 고정하지 않고, 처음에는 붙은 GPU 전체를 볼 수 있게 하되 장치 파일 권한은 모두
  닫아 둡니다(규칙 10과 같은 도구. 규칙 10의 내용은 이 절에서 바꾸지 않습니다).
  - **구현에서 정한 것(원문이 모호해서 주인에게 안전한 쪽으로 고름).** 장치를 전부 닫으면 스팟이 GPU 프로세스를 만들 수 없어 감시기가
    "먼저 쓰기 시작함"을 볼 수 없습니다. 그래서 세션은 조각마다 **시작 GPU 하나**(몫을 잡지 않는 출발점, `LABGPU_SPOT_PIECES`)를 받습니다.
    플러그인이 스팟을 받을 수 있는 GPU 중 **남은 몫(돌고 있는 스팟 몫만 셈)이 가장 많은 GPU**를 고르고(같으면 스팟 용량이 큰 쪽,
    예약 기록 없음), 메모리 상한은 `min(s, 남은 몫) × 스팟 용량`입니다. 조각이 여럿이면 앞 조각이 둔 GPU의 남은 몫을 뒤 조각이 셉니다. 받을 수 있는 GPU가 없으면 첫 GPU에 상한 1MiB로 만들어집니다.
    감시기는 그 GPU의 장치 파일을 **그 GPU가 스팟을 받을 수 있을 때만**(LENDABLE, 회수 조건 없는 LENT) 열고, 아니면 모두 닫아 둡니다
    (2.12 규칙 10의 재시작 대비 조건에 더함). 빈 스팟의 GPU가 스팟을 못 받게 되거나 돌고 있는 스팟들로 몫이 차면, 감시기가 빈 스팟을
    몫이 남은 같은 모델 GPU로 `Rehome`합니다(체크포인트 없음, 몫을 잡지 않음). 갈 곳이 없으면 그대로 두고, 일을 시작할 때 아래 규칙을 따릅니다.
- **먼저 쓰기 시작한 스팟이 그 GPU를 가집니다.** 감시기가 스팟의 GPU 사용 시작(프로세스 생김)을 처음 보면, 그 GPU의 스팟 용량
  안에서 그 스팟에 GPU를 배정합니다. 같은 GPU에 몫이 남으면 다음으로 시작하는 스팟이 이어서 받습니다(몫 계산은 규칙 3의 남은 몫과
  같은 방식을 받는 시점의 요청 몫 `s` 기준으로 씁니다. `s`는 메모리 상한 비율로만 쓰고 GPU 자리 예약에는 쓰지 않습니다).
- **GPU를 못 받은 스팟은 기다립니다(park 또는 대기).** 구현: 먼저 시작한 순서(`since`)로 몫을 채우고 넘치는 쪽이 기존 규칙 3~5로 갑니다. 빈 GPU가 없는데 GPU를 쓰려는 스팟은 규칙 4(OOM 오류, 처리기가 있을 때) 또는
  규칙 5(멈춰 두기, 처리기가 없을 때)로 GPU 밖에서 기다리며, 현황은 `parked`입니다(규칙 1-2와 같은 `parked`).
  GPU가 비면 먼저 기다린 순서로 배정하고, **2.15의 상태 파일과 재개 신호**로 알립니다(`parked` → `idle`/`running`에서 신호 45).
  이미 있는 상태 기계(2.9.1 `spot_sessions`)와 상태 파일 형식은 바꾸지 않습니다.
- **GPU를 쓰지 않는 스팟 세션은 감시기가 정리하거나 내보내지 않습니다**(사용자 결정, 이 절의 핵심). 감시기가 하는 일은 GPU
  프로세스를 옮기거나 멈춰 두거나 OOM 오류를 내는 것뿐이고, 세션이나 컨테이너를 끝내지 않습니다(규칙 9와 같음). GPU 프로세스가
  없는 스팟 세션(`idle`)은 주인이 돌아오든, 풀이 붐비든, GPU가 모자라든 건드리지 않습니다. 컨테이너 종료, `docker stop`, 세션
  삭제 요청, 프로세스 KILL은 감시기 동작에 없습니다. `park_seconds` 같은 기한 정리도 만들지 않습니다.
- **주인이 돌아왔을 때(reclaim)** 는 지금과 같습니다. GPU 위의 스팟 프로세스만 규칙 3~5로 옮기거나 멈춰 두거나 OOM 오류를 받고,
  GPU 밖의 일(CPU·RAM 작업, 파일)은 계속 돕니다. GPU를 쓰지 않는 스팟은 영향이 없습니다.
- 규칙 1-1이 막으려던 문제(빈 스팟 때문에 같은 GPU에 앉은 뒤 합이 1을 넘어 먼저 온 쪽이 밀림)는 이제 **일어날 수 있는 정상
  동작**입니다. "먼저 온 쪽"이 아니라 "먼저 쓰기 시작한 쪽"이 기준이므로, 나중에 시작한 쪽이 기다립니다. 이미 GPU를 쓰는 스팟을
  새로 시작하는 스팟이 밀어내지 않습니다.

#### 2.16.5 허용 세션 수와 슬롯 보고

- **구현(`pool.enabled = true`):** 스팟 슬롯(`<key>.shares`)의 `available_slots`와 agent 할당 맵 용량은 모두 `overcommit_max_sessions`
  (0이면 `UNLIMITED_SLOTS` = 1024)입니다. 세션 하나가 요청하는 몫은 1 이하이므로 몫 1짜리 세션이 그 수만큼 들어갑니다. 더 작게 요청하면 그보다 많이
  만들어지므로 `overcommit_max_sessions`는 몫 1 기준의 상한입니다. 감시기가 살아 있고(현황 파일이 최신) 이 종류 GPU가 이 노드에 있고 스팟이 켜져 있을
  때만 이 값이고, 아니면 0입니다(안전한 쪽). GPU가 모두 주인 것이어도 이 값입니다. 매니저가 세션마다 CPU·RAM 슬롯을 예약하는 한계(2.16.3)는 그대로라,
  풀을 넘는 CPU·RAM 요청은 코어 변경 없이는 PENDING일 수 있습니다. 꺼져 있으면 2.12 그대로(받을 수 있는 GPU 장수)입니다.
- `available_slots`는 GPU 몫이 아니라 풀과 `overcommit_max_sessions`에 맞춰 보고합니다. 스팟 세션이 GPU 장수보다 많아도
  만들어질 수 있어야 하기 때문입니다. 감시기는 GPU가 LENDABLE인 장이 0이어도(주인이 다 씀) 스팟 세션 생성은 막지 않고, GPU를
  쓰려는 순간에만 기다리게 합니다. (매니저가 세션 하나당 소수 몫 합으로 거절하지 않게 보고하는 방법은 4절.)
- 현황 파일(`status.json`)에 풀 필드를 더합니다: 풀 명목 크기, 지금 스팟 세션 수, 스팟 컨테이너 CPU·RAM 합계. 형식은 구현 때
  2.9.1에 반영합니다.

#### 2.16.6 위험

- **노드 메모리 압박.** 풀을 넘은 스팟이 노드 전체 RAM을 잠식하면 소유자도 느려질 수 있습니다. 풀 상위 cgroup `memory.max`와
  스팟 `oom_score_adj`로 막지만 UNVERIFIED입니다. `mem_floor_gib` 밑으로 내려가면 스팟을 정리하지 않고(2.16.4), 로그와 알림만
  남기고 새 스팟 GPU 배정을 멈춥니다.
- **스팟끼리의 공정성.** CPU weight는 요청 코어 수 비례, 메모리는 소프트 한도라 큰 요청이 유리합니다. GPU는 먼저 쓴 쪽이
  유리합니다(결정 사항). 오래 기다린 스팟에 대한 보정은 두지 않습니다.
- **주인 복귀와 풀.** 회수할 때 GPU만 비우고 풀 자원은 건드리지 않습니다. 풀 자원 회수가 필요한 경우(소유자가 풀 영역을
  침범)는 정의하지 않았고 4절에 둡니다.
- **UI.** WebUI는 스팟 세션의 CPU·RAM을 요청값으로 보여 줍니다. 초과 배정이면 합이 노드 용량을 넘어 보일 수 있고, 풀 사용률
  표시는 없습니다(4절).
- **GPU 안 쓰는 스팟이 영원히 남음.** 정리하지 않으므로 풀이 쓰는 사람 없는 세션으로 찰 수 있습니다. 이는 알고 받아들입니다.
  세션 수 상한(`overcommit_max_sessions`)과 사용자 스스로의 정리에 맡깁니다.

---

## 5. WebUI 세션 세부 화면 (사용자 포크 `backend.ai-webui`)

세션 세부 화면(`react/src/components/SessionDetailContent.tsx`)의 정보 표에 두 줄을 더합니다. WebUI 확장
페이지 방식으로는 이 화면에 끼워 넣을 수 없어 포크를 직접 고칩니다. 변경은 새 컴포넌트 파일 하나와
세부 화면의 몇 줄로 한정합니다.

- **포트**: 세션의 `service_ports`마다 `서비스명  호스트:호스트포트 → 컨테이너포트`. 호스트는 메인 커널의
  `agent_addr`에서 꺼낸 주소입니다(매니저 API에 포트가 열린 주소가 따로 없어서입니다. 에이전트의 RPC 주소와
  컨테이너 포트를 여는 주소가 다른 설치에서는 맞지 않을 수 있어 실기 확인 항목). 값을 누르면 복사됩니다.
  서비스가 없으면 줄을 숨깁니다.
- **GPU 대여**: 메인 커널 `live_stat`의 `*_lent`, `*_lent_since`, `*_lendable`(1.13)을 모아
  "빌려주는 중 (GPU n/m, 시작 시각부터 경과 시간)", "빌려줄 수 있음 (GPU n/m, 주인이 쉬는 중이라 스팟이 들어올 수
  있음)", "빌려주지 않음" 중 하나. `*_lendable`이 없는 옛 플러그인이면 앞의 둘만 씁니다. 해당 통계가 하나도
  없으면(스팟을 쓰지 않는 노드, 현황이 오래됨, 매니저에 Prometheus가 없음) 줄을 숨깁니다.
- **스팟 상태**: 메인 커널 `live_stat`의 `*_spot_state`, `*_spot_since`(2.14). "GPU에서 실행 중", "GPU 작업 없음",
  "회수됨: 빈 GPU를 기다리는 중", "멈춰 둠: 받지 않은 GPU를 사용함(관리자 확인 필요)", "회수됨: 옮길 GPU가 없어
  메모리 부족 오류를 보냄" 중 하나와 그 상태가 된 뒤 경과 시간. 통계가 없거나 값을 알 수 없으면 줄을 숨깁니다.
- **스팟 알림**(사용자 결정 2026-10-12): 로그인한 WebUI(데스크탑 앱 포함)가 30초마다 내 RUNNING 세션
  (`scope_id = user:<나>`)의 스팟 상태(2.14)를 읽어, 상태가 바뀔 때 WebUI 알림 목록에 올립니다. 사용자 설정
  "데스크탑 알림"이 켜져 있으면(기본값) 운영체제 알림으로도 띄웁니다. 창을 내려 두어도 멈추지 않습니다.
  - 알리는 경우: `parked`(회수됨), `oom`(메모리 부족 오류를 보냄, 가장 급함), `held`(멈춰 둠)가 되었을 때, 그리고 이
    셋 중 하나였다가 `running`으로 돌아왔을 때(다시 실행됨). 앞의 셋은 사용자가 닫을 때까지 떠 있습니다.
  - 같은 알림을 되풀이하지 않도록 세션마다 마지막으로 알린 상태를 브라우저 저장소에 둡니다. 저장소를 쓸 수 없으면
    그 창이 떠 있는 동안만 기억합니다. 처음 보는 세션이 이미 회수된 상태면 한 번 알립니다. 상태를 모르면 건너뜁니다.
  - 알림을 누르면 그 세션 세부 화면으로 갑니다.
  - 한계: WebUI가 꺼져 있으면 알리지 않습니다(서버에 메일 발송 수단이 없음).
- 문구는 i18n(`resources/i18n/ko.json`, `en.json`)의 `labgpu.*` 키로 둡니다.
- 권한: 세부 화면이 이미 쓰는 세션 조회 권한 그대로입니다(주인과 관리자).

## 3. 테스트와 검증

### 3.1 단위 테스트 (GPU 없이, `pytest`)

- `fraction`: share→제한값, 환경변수 생성
- `devalloc`: 두 입력 형태 정규화
- `procmap`: cgroup v1/v2/systemd 형식 파싱
- `detector`: 상태 전이 전부(유휴 전환, 회수 조건 각각, UNKNOWN, 재시작 직후)
- `docker`: 소유자 컨테이너의 GPU 참조 해석 순서, 스팟 컨테이너 구분
- `placement`: 머물기, 옮기기, 멈춰 두기, 되살리기(원래 GPU 포함), 내보내기, 겹친 스팟, 진행 중 제외
- `daemon`: 가짜 GPU·세션·cuda-checkpoint로 옮기기, 멈춰 두기와 되살리기, `parked.json` 저장
- `spotstatus`: 종류별 스팟 자리 수, 감시기에서 스팟을 끈 경우

### 3.2 실기 검증표

개발 환경(Windows, GPU 없음)에서는 확인할 수 없는 항목입니다. 실제 노드에서 확인하면 상태를 바꿉니다.

2026-09-24에 WSL2(Ubuntu 24.04) + Docker Desktop에서 Backend.AI 26.9.0rc1 manager·agent를 소스로 띄우고
확인했습니다. GPU는 가짜 NVML(연구실 Primary 구성 흉내)과 실제 RTX 4050 Laptop 두 가지로 돌렸습니다.

| 항목 | 상태 |
|---|---|
| 플러그인이 실제 Backend.AI 클래스와 import·할당·docker 인자 생성까지 동작 (`tests/test_plugin_integration.py`) | 확인 (26.9 소스) |
| agent 하나가 GPU 종류별 슬롯(`pro6000.shares`, `pro5000l.shares`, `a6000.shares`)을 보고하고, 매니저 `/config/resource-slots/details`(WebUI가 읽는 API)에 이름·단위와 함께 나옴 | 확인 (26.9, 가짜 NVML) |
| 종류별 세션 생성: 각 세션이 맞는 GPU에 배정되고 CPU·RAM은 공용으로 집계됨, 꽉 찬 종류의 요청은 PENDING | 확인 (26.9, 가짜 NVML) |
| 분할 할당 시 HAMi-core 환경변수가 맞게 들어감 (96GB의 0.5 → `49152m`, SM 50) | 확인 |
| 2.12 조각: 1.0 초과 스팟 요청을 `unit` 조각으로 자르기, 조각별 GPU 고르기(큰 조각부터, 남는 몫이 가장 적은 GPU)와 같은 GPU 조각 합치기, `CUDA_VISIBLE_DEVICES` 여러 GPU와 `CUDA_DEVICE_MEMORY_LIMIT_<i>`, `LABGPU_SPOT_PIECES`와 옛 형식 읽기, 조각 단위 이동·멈춤·OOM 오류·되살림·재배치 | 구현됨. 순수 논리와 가짜 NVML/Docker 컨트롤러는 단위 테스트(`tests/test_spot_pieces.py`, `tests/test_spot_move.py`, `tests/test_plugin_integration.py`)로 확인. 실기는 UNVERIFIED |
| 2.12 조각: 실제 Backend.AI 스팟 세션에서 GPU 여러 장이 `cuda:0`, `cuda:1`로 보이고 GPU마다 HAMi-core 제한이 따로 적용됨, `nvidia-smi` 표시 | UNVERIFIED (네이티브 Linux GPU 노드 필요) |
| 2.12 조각: 프로세스 하나가 GPU 여러 장을 쓸 때 cuda-checkpoint가 회수된 GPU 하나만 device-map으로 옮기고 나머지 GPU 컨텍스트는 그대로 되살림, 여러 GPU에 걸친 프로세스를 통째로 멈춰 두고 되살림 | UNVERIFIED (2026-09-27 실측은 GPU 한 장짜리 프로세스뿐) |
| 2.12 조각: 같은 세션 조각 둘이 서로 다른 GPU에 있을 때 한 GPU만 회수되어도 다른 GPU의 프로세스는 멈추지 않고 계속 돎, 장치 파일 권한(`666`/`000`)이 조각 단위로 바뀜 | UNVERIFIED |
| 2.15 스팟 상태 파일 쓰기와 재개 신호(실제 스팟 세션 안에서 inotify로 받기, 처리기를 건 프로세스만 신호 받기) | UNVERIFIED (단위 테스트만) |
| 1.14 xdg-open: 세션 안 `gh auth login`이 데스크톱 앱을 거쳐 기본 브라우저로 열림(tmux·ttyd, VS Code 화면 없이) | UNVERIFIED (단위 테스트와 download_single 실측만) |
| `get_hooks`로 넘긴 `libvgpu.so`가 agent에 의해 마운트되고 `LD_PRELOAD`에 붙음 | 확인 (`/opt/kernel/libbaihook.so:/opt/kernel/libvgpu.so`) |
| `block-compute-plugins`(모듈 경로)로 `cuda_frac`이 막히고, 설정 없는 `gpu_slot_4`는 건너뜀 | 확인 |
| 같은 etcd 설정에서 해당 GPU가 없는 노드는 슬롯 용량 0 | 확인 (실제 RTX 4050 노드에서 PRO 슬롯 0) |
| HAMi-core가 없으면 ERROR 후 장 단위(`<key>.device`)로 강등 | 확인 (실제 GPU) |
| 세션 컨테이너에 GPU가 UUID로 붙음 (`DeviceRequests`, `nvidia-smi -L`) | 확인 (실제 RTX 4050) |
| 실제 GPU 한 장을 0.5 세션 두 개가 나눠 받음 | 확인 (실제 RTX 4050, 스케줄링·환경변수까지) |
| **HAMi-core가 실제로 메모리 상한을 강제함** | **미확인.** WSL2에서는 HAMi-core 자체가 `cuInit` 후킹 재귀로 segfault합니다(Backend.AI 없이 단독 실행해도 동일). WSL의 `libcuda`가 Windows 드라이버로 넘기는 stub이라서입니다. **네이티브 Linux GPU 노드에서 확인해야 합니다.** |
| HAMi-core 빌드 | HEAD는 CUDA 12.5 이상 헤더가 필요합니다(`CUctxCreateParams`). CUDA 12.4로는 그 직전 커밋 `6b92be9`로 빌드됨. 노드의 CUDA 툴킷에 맞는 커밋을 고정해 쓰세요. |
| HAMi-core 공유 영역 파일은 같은 컨테이너 안의 다른 사용자(예: root `docker exec`)가 열면 `EACCES` | 확인. 세션 프로세스가 한 사용자로 돌면 문제없음 |
| HAMi-core `CUDA_DEVICE_SM_LIMIT`가 실제로 동작 | UNVERIFIED (네이티브 노드 필요) |
| `nvmlDeviceGetProcessUtilization`이 호스트 PID로 프로세스별 SM 사용률을 줌 | UNVERIFIED. WSL은 NVML 프로세스 정보를 주지 않음. 네이티브 노드 필요 |
| 소유자 CPU 조건(cgroup v2) | UNVERIFIED. Docker Desktop은 컨테이너 PID가 WSL 배포판에 보이지 않음 |
| **26.8.3(최신 안정판)**: 플러그인 로딩, 종류별 슬롯, 종류별 세션 배정과 HAMi-core 환경변수, 전체 테스트 61개 | 확인 (2026-09-24, WSL, 가짜 NVML) |
| **26.8.3 WebUI(26.8.1)**: 세션 생성 화면의 AI 가속기 종류 선택지가 PRO6000/PRO5000/A6000으로 나뉘고, 막대 최대값이 종류별로 2/1/1, CPU·메모리 최대값도 실제 서버 크기(21코어, 14.38GB) | 확인 (브라우저 자동 조작) |
| 26.9.0rc1에서는 세션 생성 화면의 자원 그룹 한도 요청(`accessible_scaling_groups`)이 업스트림 버그로 실패해 막대가 기본값(가속기 16, CPU 64)으로 나옴 | 업스트림 버그(2026-09-15 커밋 `700bc1c1fd`). 26.8.3에는 없음 |
| etcd `config/resource_slots`에 실제로 없는 가속기(`cuda.device` 등)가 등록되어 있으면 WebUI가 그것을 기본 선택지로 보여 줌 | 확인. 매니저가 시작할 때 넣는 것으로 보여, 운영 시 실제 종류만 남겨야 함(`e2e/prune_slots.sh`) |
| 호스트 `Xorg`가 모든 GPU에 떠 있어도 LENDABLE로 판정하고, Xorg 메모리는 빌려줄 양에서 빠지며, Xorg는 활동으로 보지 않음. 컨테이너 안의 같은 이름 프로세스와 목록에 없는 호스트 프로세스는 여전히 회수 사유 | 확인 (26.8.3, 가짜 NVML, 2026-09-25) |
| WebUI 세션 세부 화면(사용자 포크 v26.8.1 기반): "포트" 줄과 "GPU 대여" 줄. 빌려준 세션은 "빌려주는 중, GPU 1/1, 경과 시간", 아닌 세션은 "빌려주지 않음" | 확인 (26.8.3, WSL, Prometheus 포함, 브라우저 자동 조작, 2026-09-25) |
| 에이전트 재시작 뒤 매니저가 통계를 중복 합산해도 화면 값이 맞음(capacity 1 보정) | 단위 테스트로 확인 |
| 연구실 서버(26.8.3)에서 위 항목 전부 | 대부분 확인. 남은 것은 이 표의 다른 UNVERIFIED 행 |
| 연구실 Primary 플러그인 로딩: `allow-compute-plugins = ["labgpu.accelerator"]`로 순정 `cuda` 대신 `gpu_slot_1~4`, `gpu_spot_1~4`가 올라옴. 체크아웃 `.venv/lib/libvgpu.so`(HAMi-core `ec5d85a`, CUDA 12.8.1-devel 빌드)를 기본 경로로 찾아 `mode=fractional enforced=True`. 보고 슬롯 `cuda-pro6000.shares` 2, `cuda-pro5000-72.shares` 1, `cuda-a6000.shares` 1, 없는 종류 `cuda-pro5000.shares` 0 | 확인 (2026-09-26, Primary, `8402dee`, agent 로그와 매니저 `agents.available_slots`) |
| 감시기 agent 내장 기동(`8402dee`): agent가 `dolab` 계정이라 `/var/lib/labgpu`를 만들지 못해 감시기 스레드가 죽음(agent와 주인 슬롯은 정상, 스팟 자리 0). `b7b43c2`(상태를 agent `var-base-path` 아래로)와 `a9b3e6c`(`docker exec`)로 고침 | 실패 확인 (2026-09-26, Primary). 수정본은 아래 행에서 확인 |
| 새 슬롯이 DB `resource_slot_types`에 없으면 매니저 heartbeat가 `ForeignKeyViolationError`(`fk_agent_resources_slot_name_resource_slot_types`)로 계속 실패하고 `agent_resources`에 새 슬롯이 안 생김. WSL E2E는 `05_labgpu.sh`가 fixture로 넣어서 안 드러났음. 등록 스크립트에 fixture 단계 추가 | 실패 확인 후 수정 확인 (2026-09-26, Primary, `b05f828`): `resource_slot_types` 8행 생성, 12:00 이후 heartbeat 오류 없음, agent 재시작 없이 `agent_resources`에 새 슬롯 8개 |
| 감시기 agent 내장 기동(`a9b3e6c`, agent는 `dolab` 계정): 오류 없이 뜨고 agent 종료 때 `spot monitor stopped`. 상태 파일 `<var-base-path>/labgpu/status.json`이 `dolab` 소유로 5초마다 갱신. 비점유 GPU 4장이 60초 뒤 LENDABLE(`lendable_memory` PRO 5000 72GB 70765MiB, PRO 6000 각 95184MiB, A6000 46476MiB). 스팟 자리 `cuda-pro6000-spot.device` 2, `cuda-pro5000-72-spot.device` 1, `cuda-a6000-spot.device` 1, 없는 종류 0. 주인 슬롯 그대로. 테스트 69개 통과 | 확인 (2026-09-26 11:41, Primary) |
| 스팟 회수 시 소유자 작업이 실패하지 않음 (S3) | UNVERIFIED (HAMi-core 강제가 전제) |
| 스팟 플러그인: 자리 수가 감시기 판정을 따라감(빌려줄 수 있는 PRO 6000 2장 → 2), 자리가 차면 다음 스팟 세션은 대기, 스팟 컨테이너에 `LABGPU_SPOT`·`LABGPU_SPOT_UUIDS`, 매니저 슬롯 목록에 `pro6000-spot.device`("PRO6000-SPOT") | 확인 (2026-09-25, WSL 26.8.3, 가짜 NVML, `e2e/27_spot.sh`, `28_spot_scenario.sh`) |
| 감시기: 같은 GPU에 겹친 스팟을 다른 GPU로 옮김, 주인 쪽 활동에 옮길 곳이 없으면 멈춰 둠, 원래 GPU가 비면 되살림, `park_seconds` 뒤 내보냄 | 확인 (같은 환경, 가짜 cuda-checkpoint `e2e/fake_cuda_checkpoint.py`) |
| 순정 `cuda` 플러그인(`cuda.device`) + `gpu_spot_N` 조합 | UNVERIFIED |
| 스팟 GPU 고르기와 메모리 제한: `CUDA_VISIBLE_DEVICES` 순서로 고른 GPU가 `cuda:0`이 됨, 나머지 GPU는 1MiB 제한으로 쓸 수 없음(컨텍스트 생성 포함), 컨테이너 안 `nvidia-smi`의 메모리 표시 | 확인 (2026-09-27, Primary PRO 6000 ×2 + Secondary PRO 5000 ×4, `903285a`): 고른 GPU가 `cuda:0`, `CUDA_DEVICE_MEMORY_LIMIT_0`=빌려줄 수 있는 메모리(Primary 95184m, Secondary 46338m), 나머지 `1m`, 마운트 두 개 읽기 전용 |
| HAMi-core 제한을 건 채 cuda-checkpoint로 옮긴 뒤 제한이 새 GPU로 따라가는지, `CUDA_VISIBLE_DEVICES`를 순서만 바꿔 준 상태에서 이동이 되는지 | 확인 (2026-09-27, Primary PRO 6000 ×2 + Secondary PRO 5000 ×4, `903285a`): 이동 뒤 `cuda:0` 제한이 새 GPU의 빌려줄 수 있는 메모리로 다시 맞춰짐 |
| 스팟 플러그인의 GPU 고르기·환경변수·마운트(`tests/test_plugin_integration.py`) | 확인 (Primary, Backend.AI 26.8.3 소스 + agent venv Python 3.13.7: `8402dee` 66개 2026-09-25, `a9b3e6c` 69개 2026-09-26, 건너뜀 없음. `PYTHONPATH=src:<backend.ai>/src <bai venv>/bin/python -m pytest -q`) |
| 실제 GPU에서 Backend.AI 스팟 컨테이너 안의 프로세스를 cuda-checkpoint로 옮기기(호스트 PID, 모든 같은 종류 GPU를 붙인 컨테이너) | 확인 (2026-09-27, Primary PRO 6000 ×2 + Secondary PRO 5000 ×4, `903285a`): 학습 중 이동, 최대 빈틈 Primary 3.19초·Secondary 3.88초, 오류 없이 이어짐. Secondary는 연쇄 이동 두 번도 성공 |
| 즉시 OOM: `sitecustomize` 처리기 + 실시간 신호로 `torch.OutOfMemoryError`(0.46초), HAMi-core 제한을 실행 중 1MiB로 낮추면 다음 할당도 OOM, SIGUSR1은 HAMi-core가 가져가 안 됨, `uv run`에서도 동작 | 확인 (2026-09-27, Primary PRO 6000 ×2 + Secondary PRO 5000 ×4, `903285a`): 두 GPU 모두 막히면 신호 뒤 0.07초(Secondary 0.09초)에 `torch.OutOfMemoryError`, 메시지에 사유. 오류를 잡고 계속 쓰면 10.0초 뒤 멈춰 둠(GPU 사용 0, 프로세스 유지). 주인을 지우면 3초 뒤 되살아나 이어짐. 처리기 없는 프로세스(`python -S`)는 오류 없이 바로 멈춰 둠. `uv run`에서 동작 |
| 컨테이너 안(`docker exec -u root`)에서 cuda-checkpoint로 멈춰 두기·옮기기, agent가 root가 아닐 때 감시기 동작 | root로는 실패(`1398dbf`, HAMi-core `errno=13`). 세션 사용자로 실행하도록 고친 뒤 확인 (2026-09-27, Primary PRO 6000 ×2 + Secondary PRO 5000 ×4, `903285a`) |
| 스팟 세션(`cuda-pro6000-spot.device` 1): 환경변수(`LABGPU_SPOT_GPU`, 고른 GPU가 맨 앞인 `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_MEMORY_LIMIT_0=95184m`, `_1=1m`), HAMi-core 로드, 컨테이너 안 `/opt/labgpu/cuda-checkpoint`. torch 2.11(cu128): `cuda:0`이 고른 PRO 6000, 8GB 할당 성공, `cuda:1`에 100MB는 `OutOfMemoryError`(총 1024KiB). 컨테이너 안 `nvidia-smi`는 95184MiB / 1MiB. 학습을 돌리면 그 GPU가 LENT | 확인 (2026-09-27, Primary, `1398dbf`) |
| 주인 세션이 같은 GPU를 받으면 감시기가 5초 안에 이동 시작(`new owner containers`) | 감지 확인 (2026-09-27, Primary). 이동 자체는 위 행의 권한 문제로 실패 |
| 내보내기: 표시 파일에 사유 문자열, 파이썬에 `KeyboardInterrupt` | 확인 (2026-09-27, Primary, `1398dbf`). 이때는 유예 뒤 SIGKILL도 했으나, 사용자 결정으로 강제 종료를 없앰(규칙 5). 백그라운드(`&`, `nohup`)로 띄운 프로세스는 SIGINT를 무시하도록 물려받아 `KeyboardInterrupt`가 나지 않음. 강제 종료 없는 새 방식은 UNVERIFIED |
| 이동 뒤 문제(`903285a`): 새로 띄운 프로세스와 `nvidia-smi`가 처음 GPU 순서를 봐서, 주인에게 돌아간 원래 GPU가 `cuda:0`이면서 빌려줄 수 있는 메모리(약 95GB)만큼 열려 있었음. HAMi-core `Limit inconsistency` ERROR. 규칙 6과 GPU 하나만 보이게 한 변경으로 고침 | 수정 확인 (2026-09-27 19:06~19:12, Primary, `8a88d1f`): 새 세션 `device_count()=1`, `cuda:0`=고른 GPU. 이동(빈틈 3.25초) 뒤 새 `bash -lc`, `bash -c`, 셸 없는 `docker exec` python 모두 옮겨 간 GPU 하나만 봄. `Limit inconsistency` 사라짐. 통합 테스트 80개 통과 |
| 처리기가 있는 프로세스와 없는 프로세스가 섞이면 세션 전체를 오류 없이 멈춰 두던 것(`903285a`, 사용자 방침과 다름)을 프로세스마다로 고침 | 수정 확인 (2026-09-27, Primary, `8a88d1f`): `python -S` 쪽 즉시 멈춤, 처리기 쪽은 OOM을 받고 정확히 60초 뒤 멈춤, 주인이 비우자 6초 뒤 둘이 함께 되살아남. 이때 OOM이 멈춰 두기 뒤에 가서 약 2.5초 늦었고, 신호를 먼저 보내도록 순서를 바꿈(`c492e3e`). 그 뒤 두 서버 OOM 0.08~0.09초(섞이지 않은 경우) |
| 보안: 스팟 세션 안에서 `CUDA_VISIBLE_DEVICES`를 바꾸면(`B,A` 또는 `B`) 빌리지 않은 GPU B에 10GB 할당 성공, 감시기도 반응 없음(`8a88d1f`, B에 스팟이 있는 것을 허용하던 규칙). 규칙 10으로 고침 | 문제 확인 (2026-09-27 19:25, Primary). 수정(`held`, 장치 권한) 확인: T1 0.56초에 `held`, 장치 권한 뒤 T1·T2는 `No CUDA GPUs are available`, `sudo`로 풀면 4.4초 뒤 `held` |
| HAMi-core 패치 둘째판(`13e4c23`): `nvmlInit`을 선언 전에 불러 컴파일 오류(`conflicting types for 'nvmlInit'`). 선언을 넣고 `nvmlInit_v2`로 바꿈 | 문제 확인 (2026-09-27, Primary) |
| HAMi-core 패치 첫판(`b85e900`): 빌드는 되지만 `nvidia-smi`가 멈춤. `nvml_postInit` 안에서 훅이 걸린 `nvmlInit`을 다시 불러 `pthread_once` 교착. 원본 NVML 진입점만 부르도록 고침 | 문제 확인 (2026-09-27, Primary 단독 컨테이너 시험, 설치 안 함) |
| HAMi-core 패치(`6ca9d42`, 두 서버 같은 파일) 단독 시험: 빌드 성공. `nvidia-smi` 0.06초에 끝남. 스팟(`LABGPU_SPOT=1`)은 받은 GPU에만 제한, 나머지 1MiB(받은 GPU가 NVML 0번이든 1번이든). 주인 방식은 다른 GPU가 실제 값. torch 제한·OOM이 패치 전과 같고(주인 쪽 두 GPU 각각 제한도 같음), `host pid is error`가 사라짐. `Driver error at 192: 101`, `Process slot not found`는 패치 전부터 있던 것 | 확인 (2026-09-27, Primary·Secondary 단독 컨테이너, 두 서버에 설치, Backend.AI 세션 안에서도 확인) |
| 장치 파일 권한(`0210937`): 받은 GPU만 `666`, 나머지 `000`(minor가 호스트 `Device Minor`와 일치). `CUDA_VISIBLE_DEVICES=B,A`나 `B`는 `No CUDA GPUs are available`로 막힘. root `chmod`에 HAMi-core 오류 없음. `sudo chmod 666`으로 풀고 10GB를 잡으면 4.4초 뒤 `held`, 정상 학습은 영향 없음. 이동 때 권한이 새 GPU로 바뀜(빈틈 3.31초), OOM 뒤 60초에 멈춰 둠 | 확인 (2026-09-27 19:56~20:02, Primary) |
| 같은 시험의 문제: (1) 멈춰 둔 세션 되살리기가 5초마다 실패(로그에 cuda-checkpoint 자체 오류가 안 남음) (2) 그동안 두 GPU 장치가 모두 `666`으로 열려 있음(실패한 대상을 닫지 않음) (3) `held` 뒤에도 풀린 권한을 다시 닫지 않음 (4) 멈춰 둔 동안 주인에게 돌아간 GPU 장치가 열려 있음. 고침: 오류에 표준 출력까지 남김, 실패한 대상은 닫음, `held` 뒤 권한 다시 적용, 멈춰 둔 세션은 장치를 모두 닫음 | 문제 확인 (2026-09-27, Primary). 수정 확인: 되살리기 성공, 실패·멈춤 뒤 장치 닫힘(Primary 21:15, Secondary 21:28) |
| `6ca9d42` + 패치 HAMi 재시험: 새 세션과 이동 뒤 `nvidia-smi`가 받은 GPU 한 줄만 보임(표시 문제 해결), host pid 경고 없음, 이동 빈틈 3.42초, OOM 0.1초, 60초 뒤 멈춤. 문제: (1) 되살리기 `rc=1`, cuda-checkpoint `Could not restore on process ID 398: "invalid argument"`(장치 권한 차단 전 `903285a`에서는 같은 경로 성공) (2) 멈춘 직후 약 3초 동안 주인 GPU 장치가 `666`(닫기를 다음 주기로 미뤘음). (2)는 멈춰 두기 작업 안에서 바로 닫도록 고침. (1)의 원인은 장치 권한: 체크포인트 때 거쳐 간 GPU, 되살릴 때 원래·대상 GPU가 모두 열려 있어야 함(Backend.AI 밖 컨테이너, 세션 사용자 uid 실험. root는 권한을 무시해 드러나지 않음). cuda-checkpoint 작업 중에는 모두 열도록 고침 | 확인 (2026-09-27 20:55~21:00, Primary) |
| `2bcf7cd` + 패치 HAMi(held 없는 상태): 시작 권한 받은 GPU만 `666`. 이동 뒤 새 GPU만 `666`. 두 GPU를 막자 OOM 0.08초, 60초 뒤 멈춤(작업 중에는 둘 다 `666`인 것이 설계대로). 주인을 지우자 **되살리기 성공**, 학습 이어짐, 되살린 GPU만 `666`. 멈춘 뒤 안정 상태에서 모두 `000`인지는 이번에 따로 보지 못함 | 확인 (2026-09-27 21:15~21:23, Primary) |
| Secondary(`2bcf7cd` + 패치 HAMi, PRO 5000 ×4): 받은 GPU만 `666`(minor 매핑 맞음), `nvidia-smi` 한 줄, host pid 경고 없음. 이동 빈틈 4.47초, 연쇄 이동 두 번 뒤 네 장 모두 막히자 OOM 0.09초, 60.00초 뒤 멈춤. 멈춘 뒤 안정 상태에서 장치 모두 `000`(`No devices were found`), 프로세스 유지. 주인을 지우자 되살리기 성공, 되살린 GPU만 `666`, 학습 이어짐. HAMi 패치 단독 시험도 통과 | 확인 (2026-09-27 21:28~21:35, Secondary) |
| 감시기가 옮긴 뒤 새로 띄운 CUDA 프로세스마다 HAMi-core `host pid is error!`, `SET_TASK_PID FAILED - using container PID for accounting`. 이동 전에는 없음. `nvidia-smi` 표시처럼 HAMi-core가 CUDA index와 NVML(PCI) index를 같다고 보는 탓으로 추정. 사용량 기록이 컨테이너 PID 기준이 되어 제한 정확도에 영향이 있는지는 미확인 | 확인 (2026-09-27, Primary). 원인은 HAMi-core가 UUID를 0번으로 읽은 것, HAMi 패치 뒤 두 서버에서 사라짐 |
| root로 `docker exec`해 `nvidia-smi`를 돌리면 `Fail to open shrreg errno=13`(세션 사용자로는 정상) | 확인 (2026-09-27, Primary) |
| NVIDIA `cuda-checkpoint`로 실행 중인 PyTorch 프로세스를 멈춰 GPU 메모리를 비우고, 같은 종류의 다른 GPU에서 이어 가기 (드라이버 580.178.04, Backend.AI 밖 단독 프로세스, `e2e/node/cc_migrate.sh`) | 확인 (2026-09-25, Secondary, GPU 0에서 1로 이동 PASS, 체크포인트부터 잠금 해제까지 약 6.5초, 이동 후 학습 계속). Backend.AI 컨테이너 안에서는 미확인 |
| 2.16 스팟 CPU·RAM 풀: 상위 cgroup(`CgroupParent`)과 `cpu.max`·`cpu.weight`로 풀 총량 제한과 세션별 나눔, 소유자 cgroup은 영향 없음 | UNVERIFIED (네이티브 Linux 필요, 설계만) |
| 2.16 스팟 RAM: `MemoryReservation` 소프트 한도 + `OomScoreAdj` 최대로 노드 메모리 부족 시 스팟이 먼저 죽고 소유자는 영향 없음 | UNVERIFIED |
| 2.16 플러그인 도커 인자(`CgroupParent`, `OomScoreAdj`, `CpuShares`)가 코어 CPU 플러그인의 cpuset과 충돌 없이 컨테이너에 적용됨 | UNVERIFIED |
| 2.16 초과 배정: 풀 명목 크기를 넘는 스팟 세션을 매니저가 거절하지 않고 만듦(cpu·mem 슬롯 예약 문제) | 코어 변경 구현됨(2.16.3, 포크 `bai/`). 배치 필터, 트래커, DB 보유량 건너뛰기, agent 할당 맵, 컨테이너 인자 재작성은 단위 테스트로 확인. 실제 매니저+agent+Postgres 흐름과 `agent_resources` 값은 UNVERIFIED(26.8.3 E2E 필요) |
| 2.16.3 코어 변경: 스팟 컨테이너가 `spot.slice` 아래에서 `CpuShares`, `MemoryReservation`, `OomScoreAdj=1000`으로 뜨고 소유자 컨테이너는 변하지 않음, agent 재시작 뒤 라벨로 맞는 할당 맵에 복원됨 | 인자 재작성과 맵 선택은 단위 테스트로 확인. Docker 데몬 적용, 재시작 복원, 실제 OOM 순서는 UNVERIFIED (네이티브 Linux) |
| 2.16.4 GPU 미예약: 빈 스팟이 몫을 세지 않고, 먼저 쓰기 시작한 스팟이 GPU를 받고 나머지는 `parked`로 기다리다 2.15 재개 신호로 이어짐 | 구현됨(`pool.enabled`), 배치 논리는 단위 테스트(`tests/test_spot_pool.py`)로 확인. 실기는 UNVERIFIED |
| 2.16.4 GPU를 쓰지 않는 스팟은 주인 복귀·풀 압박·GPU 부족 어느 경우에도 감시기가 컨테이너를 끝내지 않음 | 단위 테스트로 확인(계획이 `Rehome` 외에는 아무 동작도 내지 않음, 소스에 stop/kill/rm 없음). 실기는 UNVERIFIED |
| 2.16.5 풀 모드 슬롯: 주인이 모든 GPU를 써도 `overcommit_max_sessions`만큼 스팟 세션을 매니저가 받음, 할당 맵 용량이 같음 | 플러그인 단위·통합 테스트로 확인(Backend.AI 26.8.3 소스). 매니저 실제 스케줄링은 UNVERIFIED |
| 2.16 메모리 바닥(`mem_floor_gib`) 밑에서 새 GPU 배정(`Rehome`, `Restore`)만 멈추고 아무것도 정리하지 않음 | 단위 테스트로 확인. 실기 UNVERIFIED |
| 2.16.4 시작 GPU를 받을 수 없는 상태(주인 사용)에서 장치 파일이 닫힌 채 만들어진 스팟이 `Rehome`으로 열림 | UNVERIFIED (실기) |

B300 임시 서버(`i-B300-TMP`, 1.11.1) 추가분. 개발 환경에는 B300이 없어 아래는 모두 실기 확인 전입니다.

| 항목 | 상태 |
|---|---|
| `*B300*` 패턴이 B300 NVML 이름(`NVIDIA B300 SXM6 AC` 등)을 고르고 다른 종류와 겹치지 않음, 키·표시 이름 규칙 | 단위 테스트로 확인 (`tests/test_selection.py`, 가짜 이름). 실제 NVML 이름은 UNVERIFIED |
| `gpu_slot_5`가 엔트리 포인트로 올라오고 `cuda-b300.shares`를 보고, 매니저 `resource_slot_types`에 등록됨 (`gpu_spot_5`는 etcd 미등록으로 끔) | UNVERIFIED (실기, 이 서버에서 agent 재시작 뒤 로그와 `agents.available_slots`로 확인) |
| B300 8장에서 HAMi-core 메모리·SM 제한 (`mode=fractional enforced=True`) | UNVERIFIED (HAMi-core가 Blackwell Ultra, 드라이버 580 / CUDA 13에서 도는지 모름) |
| B300에서 cuda-checkpoint로 옮기기 (SXM6 8장, NVLink/NVSwitch 구성) | UNVERIFIED |
| B300 NVML 프로세스별 사용량, PID에서 컨테이너 매핑, 감시기 판정 | UNVERIFIED |
| 스팟 대여를 B300 서버에서 켜기 | 하지 않기로 결정됨 (reserved 전용) |

## 4. 열린 질문

- **세션 모아 담기(bin packing).** 업스트림 `fill`은 가장 여유 있는 GPU부터 고르므로, 0.25 세션 네 개는
  GPU 네 장에 흩어집니다. 스팟에 통째로 빌려줄 GPU를 남기려면 가장 덜 빈 GPU부터 고르는 할당 맵
  (`FractionAllocMap` 하위 클래스)이 필요합니다. affinity hint 처리와 충돌하지 않게 만드는 방법을 검토해야 합니다.

- 소유자가 GPU 메모리를 크게 잡은 채 쉬는 경우(예: 70GB 모델 상주) 빌려줄 여유가 거의 없습니다.
  이런 GPU를 대시보드로 보여 주고 정책(세션 정리 권고)으로 풀지 결정해야 합니다.
- 크레딧: 빌려준 GPU 시간의 소유자별 집계와 우선순위 반영은 아직 없습니다.
- **스팟 공유 풀 초과 배정과 코어(2.16).** 사용자 승인(2026-10-24)으로 후보 (a)(스팟 cpu·mem을 노드 예약에서 뺌)와 (b)(스팟은 코어 고정 대신 공유)를 포크 `bai/`에 구현했습니다(2.16.3 "코어 변경", 기본 꺼짐). 남은 일: 26.8.3 E2E와 네이티브 Linux에서 실제 확인, 업스트림 병합 때 충돌 점검(`db_source.py`, `resources.py`, `docker/agent.py`), 기존 컨테이너에 라벨이 없는 문제, 하드 메모리 한도가 없는 스팟의 노드 OOM 순서. (c)(스팟 전용 agent)는 쓰지 않음.
- **`available_slots`와 소수 몫.** (플러그인 쪽은 `overcommit_max_sessions`를 용량으로 보고하도록 구현함, 2.16.5. 몫이 작은 세션은 그 수를 넘게 만들어지는 한계가 남음.) 2.16.5처럼 GPU 몫을 예약하지 않으면 스팟 슬롯 용량을 무엇으로 보고해야 매니저가 세션 수를
  GPU 장수 이상으로 허용하는지 정해야 합니다(슬롯 이름 `.shares`는 WebUI 소수 입력 때문에 유지).
- **풀 안 메모리 부족 시 스팟 간 OOM.** 풀을 넘어 쓰는 스팟끼리는 커널 OOM으로 죽을 수 있고, 이는 "GPU 안 쓰는 스팟은 정리하지
  않는다"와 감시기 책임이 아니라는 선에서만 맞습니다. 사용자에게 알리는 방법(2.15 상태 파일에 풀 압박 필드)을 정해야 합니다.
- **풀 자원 회수.** 소유자 세션이 몰려 노드 RAM이 모자랄 때, 풀 상위 cgroup의 한도를 감시기가 낮출지(스팟 쪽 메모리만 줄임)
  결정해야 합니다. 어떤 경우에도 소유자 RAM은 줄이지 않습니다.
- **WebUI 표시.** 초과 배정된 스팟 CPU·RAM(요청 합 대비 풀 크기)과 풀 사용률을 세션 세부 화면(5절)에 보일지.
- **스팟 간 공정성.** GPU는 먼저 쓴 쪽, CPU는 요청 비례라는 결정 외에 오래 기다린 스팟에 대한 보정이 필요한지.
