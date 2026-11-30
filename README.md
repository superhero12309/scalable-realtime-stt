# Scalable Concurrent Real-Time Speech-to-Text

Dự án dùng NVIDIA NeMo FastConformer + RNN-T, ưu tiên kiểm chứng từng giai
đoạn trên RTX 4060 Laptop 8 GB. Checkpoint mặc định nhận dạng **tiếng Anh**;
không tuyên bố hỗ trợ tiếng Việt. Tài liệu này viết bằng tiếng Việt.

Đã kiểm chứng **Phase 0: nhận dạng tệp âm thanh** trên GPU. Chưa có giao diện
web, streaming, nhiều người dùng hoặc dynamic batching. Chỉ chuyển sang
Phase 1 sau khi nhận dạng thật vượt qua kiểm tra đầu vào/đầu ra.

```text
Tệp âm thanh → đọc/mono/resample 16 kHz → NeMo FastConformer → RNN-T → văn bản + RTF
```

`asr.py` chứa CLI, kiểm tra môi trường, chuẩn hóa âm thanh, nạp một model và
đo suy luận. `requirements.txt` giữ các dependency trực tiếp. `tests/test_asr.py`
kiểm tra âm thanh mà không tải model. Chưa tạo `app.py`, `scheduler.py` và
`static/` vì chưa đến giai đoạn sử dụng chúng.

## Môi trường và cài đặt

Chạy trong **Ubuntu WSL2**, không dùng Python Windows hiện tại. Kiểm tra ban
đầu: Windows Python 3.10.11, PyTorch 2.12.0+cpu, không có NeMo; driver
581.29 nhìn thấy RTX 4060 Laptop 8188 MiB. WSL2 Ubuntu có Python 3.12.3 và
nhìn thấy cùng GPU. Con số CUDA trên `nvidia-smi` là mức driver hỗ trợ,
không có nghĩa PyTorch hiện tại có CUDA.

Từ PowerShell:

```powershell
wsl -d Ubuntu
```

Trong Ubuntu:

```bash
cd '/mnt/d/CS232 - Concurrent Speech-to-text/scalable reatime_demo'
# Chỉ cần lệnh apt nếu các thư viện hệ thống chưa được cài.
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential libsndfile1 ffmpeg
python3 -m venv ~/.venvs/scalable-stt
source ~/.venvs/scalable-stt/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python asr.py --check-env
```

Chọn NeMo 2.5.3 với API có thể đối chiếu theo tag; PyTorch 2.7.1 dùng CUDA
12.8. Cấu hình này đã chạy được model trên máy này.
Pin thêm `datasets==3.6.0`, `pyarrow==20.0.0`: lượt chạy đầu thất bại vì
Arrow 26.0.1 cần NumPy 2, trong khi NeMo ASR 2.5.3 yêu cầu NumPy <2.
Không cài toàn bộ extra `all`. Cần Internet cho lần tải dependency và model
đầu tiên; model được cache bởi Hugging Face/NeMo ngoài Git repository.

## Chạy Phase 0

```bash
source ~/.venvs/scalable-stt/bin/activate
cd '/mnt/d/CS232 - Concurrent Speech-to-text/scalable reatime_demo'
python asr.py '/mnt/d/CS232 - Concurrent Speech-to-text/verification_audio.wav' --device cuda --warmup --output results/phase0.json
python -m unittest discover -s tests -v
```

Kết quả thực đo ngày 01/12/2026, một lượt đã warmup, FP32, RTX 4060 Laptop:

| Tệp | Âm thanh (s) | Suy luận (s) | RTF | Peak allocated / reserved (MiB) |
| --- | ---: | ---: | ---: | ---: |
| `jfk.flac` | 11.000 | 0.07594 | 0.006904 | 536.78 / 620.00 |

Transcript thực: `and so my fellow americans ask not what your country can do
for you ask what you can do for your country`. Đây là phép đo nhận dạng tệp,
không phải benchmark streaming hay số người dùng đồng thời. Bốn kiểm thử âm
thanh đều đạt; `pip check` không báo dependency hỏng sau khi sửa Arrow.
JSON đầy đủ ở `results/phase0-jfk.json` (không đưa vào Git). Có thể tải lại
[mẫu JFK trong bộ kiểm thử Whisper](https://github.com/openai/whisper/blob/main/tests/jfk.flac):

```bash
mkdir -p results
curl -L https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac -o results/jfk.flac
python asr.py results/jfk.flac --device cuda --warmup --output results/phase0-jfk.json
```

Hoặc dùng tệp tiếng Anh của bạn:

```bash
python asr.py /path/to/speech.wav --device cuda
python asr.py /path/to/speech.wav --model nvidia/stt_en_fastconformer_hybrid_large_streaming_multi
```

CLI in thời lượng, thời gian suy luận, RTF và transcript thực. `--output`
lưu JSON có môi trường và bộ nhớ GPU. `--warmup` chạy thêm một lượt không
đưa vào số đo; tùy chọn này tốn thêm thời gian. Suy luận dùng FP32 và
`torch.inference_mode()`; chưa đánh giá mixed precision.

RTF = thời gian suy luận / thời lượng âm thanh. Đồng bộ CUDA trước và sau
suy luận để tránh đo riêng thời gian khởi chạy kernel. Số đo bao gồm phần
xử lý bên trong `model.transcribe()`, không phải thời gian kernel GPU thuần;
không gồm tải model, mono/resample hoặc ghi WAV tạm. Model được nạp một lần
cho mỗi tiến trình CLI. Không đặt giới hạn RTF giả định cho GPU của bạn.

Đầu vào được đọc bằng libsndfile, gộp kênh bằng trung bình và resample bằng
polyphase một lần cho cả tệp. Tệp rỗng và NaN/Inf bị từ chối. CLI dùng WAV
tạm kiểu FLOAT và xóa khi kết thúc, kể cả khi suy luận lỗi. Các định dạng
libsndfile không đọc được phải chuyển sang WAV trước:

```bash
ffmpeg -i input.m4a -ac 1 -ar 16000 speech.wav
```

## Lộ trình sau khi Phase 0 đạt

1. Phase 1: FastAPI/WebSocket, AudioWorklet, microphone và tab audio; một
   người dùng. Sẽ kiểm tra API cache-aware chính thức trước khi triển khai.
2. Phase 2: tách buffer/cache/hypothesis cho từng phiên, dùng chung model,
   worker GPU tuần tự; kiểm thử lần lượt hai rồi bốn người dùng.
3. Phase 3: scheduler công bằng, hàng đợi có giới hạn. Chỉ gọi là dynamic
   batching nếu nhiều trạng thái được đưa vào **một** lần suy luận GPU.
4. Phase 4: client phát âm thanh theo thời gian thực; tăng 1/2/4/8/16/32
   người dùng khi độ trễ và VRAM cho phép. Đo trung bình/P95 độ trễ, queue,
   RTF, throughput, bộ nhớ, quá tải và công bằng.

Chưa có lệnh chạy web, chia sẻ tab hoặc benchmark nhiều phiên vì chưa có
các chức năng đó. Trong Phase 1, tab audio phụ thuộc trình duyệt và việc
người dùng bật chia sẻ âm thanh. `transcribe()` cho từng đoạn độc lập không
được xem là native streaming. Cache encoder và hypothesis RNN-T phải được
giữ qua các chunk; không nhận dạng lại toàn bộ lịch sử.

## Nguồn API và giới hạn

- [Checkpoint tiếng Anh và hướng dẫn chính thức](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi)
- [Tài liệu mô hình NeMo](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html)
- [Hướng dẫn cài NeMo](https://docs.nvidia.com/nemo-framework/user-guide/25.04/installation.html)
- [API hybrid RNN-T/CTC theo tag 2.5.3](https://github.com/NVIDIA-NeMo/NeMo/blob/v2.5.3/nemo/collections/asr/models/hybrid_rnnt_ctc_models.py)

API đã đối chiếu gồm `ASRModel.from_pretrained()`,
`change_decoding_strategy(decoder_type="rnnt")` và
`transcribe(audio=[...], return_hypotheses=True)`. Không dùng decoder CTC.
Kiểm thử tiền xử lý không thay thế kiểm thử model thật. Không có số liệu
benchmark nào được tự tạo. Chưa cấu hình GitHub remote; chỉ commit nội bộ
khi kiểm thử tương ứng đạt.
