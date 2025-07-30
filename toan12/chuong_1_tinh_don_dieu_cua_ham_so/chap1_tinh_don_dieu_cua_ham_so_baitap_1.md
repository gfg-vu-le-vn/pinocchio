# Củng cố Hàm Số – Phần 1: Bài Tập & Lời Giải Chi Tiết  

---

## A. EXERCISES  

1. **Bài 1 – Cực trị hàm số**  
   Tìm điểm cực đại (CĐ) và cực tiểu (CT) của hàm  
   `f(x) = x – sin 2x + 2`.

2. **Bài 2 – Luyện thêm về cực trị**  
   Tìm CĐ, CT của mỗi hàm:  
   a. `f(x) = cos x + ½ cos 2x`  
   b. `f(x) = sin 2x + cos 2x`

3. **Bài 3 – Cực đại trong (0; π)**  
   Giá trị CĐ của hàm `y = x + 2 cos x` trên khoảng (0; π) là  
   A. 5π⁄6 + √3 B. 5π⁄6 – √3 C. π⁄6 + √3 D. π⁄6 – √3

4. **Bài 4 – Đếm số cực trị (THPT 2019)**  
   Cho `f′(x) = x(x + 2)²` với mọi x∈ℝ. Số điểm cực trị của f là  
   A. 0 B. 3 C. 2 D. 1

5. **Bài 5 – Bậc-cao hơn**  
   Cho `f′(x) = x(x – 1)²(x – 2)³(x – 3)(x – 4)⁴`. Khẳng định đúng:  
   A. Hàm có 5 cực trị B. 4 cực trị C. 2 CĐ & 1 CT D. 2 CT & 1 CĐ

---

## B. DETAILED SOLUTIONS & TIPS  

### Bài 1  

**Lời giải (≤15 bước)**  
1. `f′(x) = 1 – 2 cos 2x`.  
2. Đặt `f′(x) = 0` ⇒ `cos 2x = ½`.  
3. `2x = ±π⁄3 + 2πk` ⇒ `x₁ = π⁄6 + πk`, `x₂ = –π⁄6 + πk`.  
4. `f″(x) = 4 sin 2x`.  
5. Tại `x₁`: `sin 2x = sin π⁄3 = √3⁄2 > 0` ⇒ `f″(x₁) > 0` ⇒ **CT**.  
6. Tại `x₂`: `sin 2x = –√3⁄2 < 0` ⇒ `f″(x₂) < 0` ⇒ **CĐ**.  
7. Giá trị tại CT, CĐ:  
   • `f(x₁) = π⁄6 – √3⁄2 + 2`  
   • `f(x₂) = –π⁄6 + √3⁄2 + 2`.

**Common mistakes & tips**  
- Quên nhân 2 khi đạo hàm `sin 2x`.  
- Nhớ: `f″ > 0` ⇒ CT, `f″ < 0` ⇒ CĐ.  

---

### Bài 2a  

1. `f′(x) = –sin x – sin 2x`.  
2. Viết `sin 2x = 2 sin x cos x`.  
3. `f′(x) = –sin x (1 + 2 cos x) = 0`.  
4. Hai trường hợp:  
   • `sin x = 0` ⇒ `x = kπ`.  
   • `cos x = –½` ⇒ `x = 2π⁄3 + 2πk` hoặc `4π⁄3 + 2πk`.  
5. `f″(x) = –cos x – 2 cos 2x`.  
6. Tra dấu `f″(x)` (hoặc bảng dấu `f′`) để phân loại CĐ, CT.  

**Tips**  
- Khi gặp `sin + sin`, rút sin x chung để dễ giải.  

---

### Bài 2b  

1. `f′(x) = 2 (cos 2x – sin 2x)`.  
2. Đặt `cos 2x – sin 2x = 0` ⇒ `tan 2x = 1`.  
3. `2x = π⁄4 + πk` ⇒ `x = π⁄8 + πk⁄2`.  
4. `f″(x) = –4 (sin 2x + cos 2x)`.  
5. Thay từng nghiệm, xét dấu `f″` để biết CĐ hay CT.  

**Tips**  
- Điều kiện `tan = 1` ⇒ góc = 45° + k.  

---

### Bài 3  

1. `y′ = 1 – 2 sin x`.  
2. Giải `y′ = 0` ⇒ `sin x = ½` ⇒ `x₁ = π⁄6`, `x₂ = 5π⁄6`.  
3. Tính `y(π⁄6) = π⁄6 + √3`.  
4. Tính `y(5π⁄6) = 5π⁄6 – √3`.  
5. So sánh: `π⁄6 + √3` lớn hơn.  
6. **CĐ = π⁄6 + √3 ⇒ chọn C**.

**Common mistakes & tips**  
- Khoảng (0; π) là **mở**, không xét 0 hoặc π.  
- Luôn so sánh giá trị hàm tại mọi điểm tới hạn trong khoảng.  

---

### Bài 4  

1. `f′(x) = x(x + 2)²`.  
2. Nghiệm của `f′`: `x = 0` (lẻ), `x = –2` (chẵn).  
3. Dấu `f′` quanh `–2`: cùng âm ⇒ **không** cực trị.  
4. Dấu `f′` đổi (– → +) qua `0` ⇒ CT duy nhất.  
5. **Có 1 cực trị ⇒ chọn D**.

**Tips**  
- Số mũ chẵn ⇒ dấu không đổi ⇒ không có CĐ/CT.  

---

### Bài 5  

1. Nghiệm `f′(x) = 0`:  
   `x = 0, 1, 2, 3, 4` với bội số 1, 2, 3, 1, 4.  
2. Bội **lẻ** ⇒ có đổi dấu ⇒ ứng với cực trị.  
   • Lẻ: x = 0, 2, 3 → 3 điểm.  
3. Lập bảng dấu nhanh →  
   • x = 0: (– → +) ⇒ **CT**  
   • x = 2: (+ → –) ⇒ **CĐ**  
   • x = 3: (– → +) ⇒ **CT**  
4. **2 CT & 1 CĐ ⇒ chọn D**.

**Tips**  
- Nhớ quy tắc: bội lẻ → đổi dấu; bội chẵn → không đổi.  

---

## C. ANSWER KEY  

| Bài | Đáp án | Loại cực trị | Ghi chú |
|-----|--------|--------------|---------|
| 1 | Điểm CĐ: x = –π⁄6 + πk<br>Điểm CT: x = π⁄6 + πk |  |  |
| 2a | x = kπ, 2π⁄3+2πk, 4π⁄3+2πk | Phân loại theo `f″` |  |
| 2b | x = π⁄8 + πk⁄2 | Phân loại theo `f″` |  |
| 3 | C (π⁄6 + √3) | CĐ |  |
| 4 | D (1 cực trị tại x = 0) | CT |  |
| 5 | D (2 CT & 1 CĐ) | CT tại 0, 3; CĐ tại 2 |  |

> Bạn có thể in nguyên trang này để làm worksheet cho học sinh. Mỗi lời giải đã giới hạn ≤ 15 dòng, dùng từ dễ hiểu và tô sáng công thức quan trọng trong `inline code`. Chúc các em học tốt!