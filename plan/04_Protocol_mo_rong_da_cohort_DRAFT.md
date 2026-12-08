# Protocol mở rộng đa cohort · NCHU_5090_A03-EXT · BẢN NHÁP v0

**Trạng thái: DRAFT, chưa khóa.** Director soạn 2026-11-21 theo yêu cầu Tuan. Chỉ khóa sau khi có LIT02 (danh sách
cohort đã xác minh) và Tuan duyệt. Pilot (plan 03, A1–A5) giữ nguyên và không được phân tích lại.

## Mục tiêu

Kiểm xem phạt lệch nhãn E (A1) có lặp lại trên nhiều cohort đích độc lập không, và độ lớn E phụ thuộc vào gì
(tỷ lệ AFL, ngân sách nhãn cục bộ, kiến trúc mô hình). Đây là phần plan 03 ghi là cần cho tiềm năng Q1.

## Giả thuyết (khóa trước khi mở test mỗi cohort)

- **H1 (confirmatory, mỗi cohort):** với M3 (giữ nguyên weights T04), CI 95 % của E không chứa 0.
- **H2 (confirmatory, gộp):** ước lượng gộp E theo random-effects (DerSimonian–Laird, hoặc REML nếu ≥ 5 cohort)
  có CI không chứa 0.
- **Phụ:** quan hệ giữa E và tỷ lệ AFL/(AF+AFL) mỗi cohort (meta-regression, mô tả nếu < 5 cohort); đảo thứ hạng
  M1–M3; ngân sách nhãn 50–500.
- Đa so sánh: H1 báo theo từng cohort, không điều chỉnh, H2 là kết luận chính; nêu rõ trong bài.

## Tiêu chí chọn cohort (áp dụng lên bảng LIT02)

1. Công khai hoặc truy cập credentialed được Tuan xin; giấy phép cho phép nghiên cứu.
2. AF và cuồng nhĩ có nhãn **riêng** (mã hoặc từ vựng xác định), ≥ 30 ca cuồng nhĩ mỗi split sau loại trừ.
3. Định danh bệnh nhân, hoặc tài liệu nguồn nói một ECG/người.
4. ECG 12 chuyển đạo, ≥ 10 s, tần số lấy mẫu chuyển được về 500 Hz.
5. Không chồng bản ghi với PTB-XL hoặc LSAS batch 01–10 (kiểm trùng waveform exact như T01).
6. Audit nhãn theo batch/site như T03 trước khi khóa (phát hiện kiểu LSAS phải được bắt trước khi chạy mô hình).

## Thiết kế mỗi cohort (giống A3–A5)

Gate dữ liệu (T01–T03 tương đương) → split 50/50 theo người, phân tầng theo nhãn, salt riêng cho cohort →
chấm điểm calibration bằng M1–M3 đã khóa → khóa A5 cho cohort → mở test một lần → E, P_null, bootstrap 2.000.
Mỗi cohort có FREEZE_RECEIPT riêng. Không train lại mô hình nguồn.

## Rủi ro đã biết

- Nhãn trong nhiều nguồn PhysioNet/CinC 2021 có thể đã được gộp hoặc ánh xạ lại (UNKNOWN, chờ LIT02 Part B).
- Ít cohort có ≥ 30 ca cuồng nhĩ riêng (UNKNOWN).
- Chapman-Shaoxing/Ningbo có thể chồng LSAS (cần kiểm trùng).

## Việc cần trước khi khóa

- LIT02 report (cohort matrix + label semantics).
- Tuan xin quyền truy cập cho các cohort credentialed.
- Director chọn cohort, ghi số ca dự kiến, viết đặc tả khóa dạng file riêng như `AMENDMENT_A5_ANALYSIS_SPEC.md`.
