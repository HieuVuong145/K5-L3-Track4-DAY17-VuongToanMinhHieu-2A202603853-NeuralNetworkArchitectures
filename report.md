# Báo cáo Day 17 · Neural Network Architectures

- **Họ và tên**: Vương Toàn Minh Hiếu
- **MSSV**: 2A202603853
- **Lớp / Track**: K5 L3 · Track 4 · Day 17

---

## 1. So sánh MLP và CNN (vai trò của dùng chung kernel)

| Model | Config | Params | `val_acc` (3 seeds) | `test_acc` (3 seeds) | `train_s` | `p95_ms` |
|---|---|---|---|---|---|---|
| `raw_mlp` | `default` | 50,890 | 95.23 ± 0.41% | 95.83 ± 0.34% | 0.6s | 0.010 ms |
| `cnn` | `w8-flatten` | 9,098 | 98.17 ± 0.20% | 98.48 ± 0.08% | 14.6s | 0.264 ms |

- **Nhận xét**: CNN (`9,098` tham số) dùng ít hơn MLP (`50,890` tham số) **~5.6 lần**, nhưng `val_acc` cao hơn **+2.94 điểm phần trăm** (`98.17%` vs `95.23%`).
- **Vai trò của việc dùng chung kernel (*weight sharing*)**: Thay vì cấp một trọng số riêng cho mỗi pixel ở từng tọa độ (như lớp tuyến tính của MLP), `conv2d` dùng **cùng một bộ lọc 3×3** trượt qua mọi vị trí của ảnh. Nhờ đó mô hình giảm mạnh số tham số, học được các đặc trưng cục bộ (cạnh, nét cong) bất kể vị trí xuất hiện, và khái quát hóa tốt hơn nhiều dù chỉ train 2 epoch.

---

## 2. Ảnh hưởng của phép xáo trộn pixel (`--permute`, seed 0)

| Model | Config | `val_acc` (gốc) | `val_acc` (`--permute`) | Chênh lệch | `test_acc` (gốc → `--permute`) |
|---|---|---|---|---|---|
| `raw_mlp` | `default` | 94.82% | 95.28% | +0.46% | 95.52% → 95.86% |
| `cnn` | `w8-flatten` | 98.38% | 94.60% | -3.78% | 98.45% → 94.94% |

- **Giải thích**:
  - **`raw_mlp`** duỗi phẳng ảnh thành vector 784 chiều và kết nối đầy đủ (*fully connected*) tới lớp ẩn, nên không phụ thuộc vào thứ tự hàng/cột ban đầu. Khi áp dụng cùng một hoán vị cố định cho cả train, val và test, độ chính xác của MLP gần như không bị ảnh hưởng.
  - **`cnn`** dựa vào cấu trúc không gian 2D: các pixel lân cận nhau trong ô 3×3 mới tạo thành nét chữ có nghĩa. Khi xáo trộn pixel, mối quan hệ lân cận bị phá vỡ hoàn toàn, kernel 3×3 chỉ gom các pixel rời rạc không liên quan nên độ chính xác giảm rõ rệt (`-3.78%` trên val).

---

## 3. Thử nghiệm Bước 3 tại `seed 0` (Hướng A & Hướng B)

Mốc lọc từ CNN gốc (`w8-flatten`, `seed 0`): `val_acc = 98.38%`, ngưỡng giữ lại tối thiểu là `98.38% - 0.50% = 97.88%`.

| Model | Config | Params | `val_acc` | `val_shift4` | `test_acc` | `shift4_acc` | `p95_ms` | `train_s` | Đạt ngưỡng? |
|---|---|---|---|---|---|---|---|---|---|
| `cnn` (gốc) | `w8-flatten` | 9,098 | 98.38% | 61.38% | 98.45% | 62.74% | 0.264 | 15.4 | Mốc |
| `cnn` | `w8-flatten-aug2` | 9,098 | **98.04%** | **90.94%** | 98.56% | 91.72% | 0.250 | 16.4 | **Đạt (Chọn)** |
| `cnn_attn` | `default` | 15,306 | 97.94% | 85.00% | 97.96% | 86.22% | 0.365 | 26.4 | Đạt |
| `cnn` | `w16-flatten` | 20,490 | 98.62% | 68.50% | 98.85% | 69.61% | 0.315 | 20.5 | Đạt |
| `cnn` | `w8-flatten-bn` | 9,146 | 98.14% | 63.80% | 98.52% | 66.71% | 0.418 | 18.1 | Đạt |
| `cnn` | `w8-flatten-drop0.2` | 9,098 | 98.16% | 61.90% | 98.39% | 63.72% | 0.312 | 16.4 | Đạt |
| `cnn` | `w8-flatten-ep4` | 9,098 | 98.74% | 61.64% | 98.73% | 63.38% | 0.287 | 31.7 | Đạt |
| `cnn` | `w8-gap` | 1,418 | 66.26% | 64.78% | 66.73% | 65.00% | 0.264 | 15.8 | Không |
| `gru` | `default` | 22,762 | 97.14% | 52.64% | 97.73% | 51.47% | 0.250 | 7.6 | Không |
| `lstm` | `default` | 24,714 | 97.08% | 49.88% | 97.53% | 50.23% | 0.234 | 9.1 | Không |
| `mamba` | `default` | 18,474 | 96.26% | 39.96% | 96.84% | 41.39% | 7.240 | 692.9 | Không |
| `vit` | `default` | 19,594 | 93.42% | 52.92% | 93.65% | 54.03% | 0.613 | 18.3 | Không |
| `rnn` | `default` | 13,066 | 92.42% | 47.86% | 92.68% | 48.34% | 0.114 | 3.9 | Không |

- **So sánh với các kiến trúc khác & đánh đổi**:
  - `cnn_attn` (CNN + self-attention) đạt `val_acc = 97.94%` và đặc biệt `val_shift4 = 85.00%` (tốt hơn hẳn CNN gốc `61.38%`) nhờ cơ chế attention tổng hợp thông tin toàn cục giữa 49 vị trí 7×7, nhưng phải đánh đổi tăng tham số (`15,306` vs `9,098`), thời gian train (`26.4s` vs `15.4s`) và độ trễ (`0.365 ms` vs `0.264 ms`).
  - Các kiến trúc chuỗi theo từng hàng (`gru`, `lstm`, `rnn`, `mamba`) có `val_acc` thấp hơn CNN (nhất là `rnn` 92.42%) và chịu dịch ảnh kém (`val_shift4` ~40–53%) vì không có tính bất biến tịnh tiến 2D; `mamba` chậm nhất trên CPU (`692.9s` train, `7.24 ms` p95) do vòng lặp Python theo 28 bước.
  - `vit` (19,594 params) chỉ đạt `93.42%` sau 2 epoch vì Transformer thiếu *inductive bias* không gian như CNN khi train ít epoch trên dữ liệu nhỏ.
  - `cnn` với `--head gap` (`1,418` params) mất thông tin vị trí tuyệt đối nên chỉ đạt `66.26%` sau 2 epoch.

---

## 4. Cấu hình được chọn, kết quả 3 seed và rủi ro thực tế

- **Cấu hình chọn**: **`cnn` với `--augment 2`** (tên config: `w8-flatten-aug2`).
- **Lý do chọn**: Trong tất cả các cấu hình vượt ngưỡng `val_acc >= 97.88%` ở `seed 0`, `cnn w8-flatten-aug2` có **`val_shift4` cao nhất (90.94%)**, giữ nguyên số tham số (`9,098`) và độ trễ (`0.250 ms`), thời gian train chỉ tăng nhẹ (`16.4s`).

| Model & Config | `val_acc` | `val_shift4` | `test_acc` | `shift2_acc` | `shift4_acc` |
|---|---|---|---|---|---|
| `cnn` · `w8-flatten` (gốc, 3 seeds) | 98.17 ± 0.20% | 60.53 ± 1.44% | 98.48 ± 0.08% | 95.24 ± 0.78% | 62.95 ± 1.46% |
| `cnn` · `w8-flatten-aug2` (chọn, 3 seeds) | 97.95 ± 0.09% | **90.10 ± 0.74%** | **98.52 ± 0.04%** | **97.72 ± 0.10%** | **91.08 ± 0.58%** |

- **Rủi ro khi sử dụng thực tế**: Mô hình chỉ được augment bằng phép dịch tịnh tiến ngẫu nhiên `±2` pixel trên nền sạch đã chuẩn hóa. Khi triển khai thực tế, chữ số có thể bị **xoay, nghiêng, phóng to/thu nhỏ, nhiễu nền hoặc lệch quá 4 pixel sát mép ảnh** (dẫn đến mất nét), khi đó độ chính xác sẽ suy giảm mạnh nếu không bổ sung thêm các phép biến đổi tương ứng và đánh giá trên dữ liệu thực tế.

---

## Bonus · Bước 4: Diffusion (TinyUNet, 349,633 tham số)

| Sampler | Số lần gọi mạng | Thời gian sinh 64 ảnh | Thời gian / 1 lần gọi | File ảnh |
|---|---|---|---|---|
| `ddim_eta1` | 200 | 12.63 s | 63.1 ms | `samples_200.png` |
| `ddim_eta1` | 20 | 1.27 s | 63.7 ms | `samples_20.png` |
| `ddim_eta1` | 5 | 0.32 s | 63.9 ms | `samples_5.png` |

- **Nhận xét**: Thời gian sinh 64 ảnh tỉ lệ tuyến tính với số lần gọi mạng (`12.63s` → `1.27s` → `0.32s`, mỗi lần gọi mạng tốn ~63–64 ms). Ở **200 bước**, ảnh sinh ra rõ nét và giống chữ số viết tay nhất; giảm xuống **20 bước** tiết kiệm gấp ~10 lần thời gian nhưng nét chữ bắt đầu hơi nhòe/nhiễu; ở **5 bước** nhanh nhất (~40 lần nhanh hơn 200 bước) nhưng chất lượng ảnh mờ và biến dạng rõ rệt do bước khử nhiễu quá thưa.
