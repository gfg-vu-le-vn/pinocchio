### **Tính đơn điệu của hàm số**

#### **Định nghĩa**
> Cho hàm số $y = f(x)$ xác định trong khoảng $(a,b)$.
> *   Hàm số $y = f(x)$ **đồng biến** trong $(a,b)$ khi:
>     $$\forall x_1, x_2 \in (a,b): x_1 < x_2 \implies f(x_1) < f(x_2)$$
> *   Hàm số $y = f(x)$ **nghịch biến** trong $(a,b)$ khi:
>     $$\forall x_1, x_2 \in (a,b): x_1 < x_2 \implies f(x_1) > f(x_2)$$

#### **Định lý 1**
> Cho hàm số $y = f(x)$ có đạo hàm trong $(a,b)$.
> *   Nếu $f'(x) > 0, \forall x \in (a,b)$ thì hàm số $f$ đồng biến trong $(a,b)$.
> *   Nếu $f'(x) < 0, \forall x \in (a,b)$ thì hàm số $f$ nghịch biến trong $(a,b)$.

---
*page 1*

#### **Ví dụ 1**
**Xét tính đơn điệu của hàm số (tìm các khoảng đồng biến và nghịch biến): $y = x^3 - x^2 - x + 1$**

*   Tập xác định: $D = \mathbb{R}$
*   Đạo hàm: $y' = 3x^2 - 2x - 1$.
*   Đây là một tam thức bậc hai, có 2 nghiệm phân biệt là $x_1 = 1$ và $x_2 = -\frac{1}{3}$.

> #### **Nhắc lại: Dấu của tam thức bậc hai**
> Cho $f(x) = ax^2 + bx + c, a \neq 0$.
> *   **Trường hợp $\Delta > 0$**: Tam thức có 2 nghiệm phân biệt $x_1, x_2$ (với $x_1 < x_2$).
>     *   Trong khoảng $(x_1, x_2)$, $f(x)$ trái dấu với $a$.
>     *   Ngoài khoảng $[x_1, x_2]$, $f(x)$ cùng dấu với $a$.
> *   **Trường hợp $\Delta = 0$**: Tam thức có nghiệm kép $x_0$.
>     *   $f(x)$ luôn cùng dấu với $a$ (trừ tại $x = x_0$ thì $f(x_0)=0$).
> *   **Trường hợp $\Delta < 0$**: Tam thức vô nghiệm.
>     *   $f(x)$ luôn cùng dấu với $a$.

Trở lại với ví dụ 1, ta có bảng biến thiên của hàm số $y = x^3 - x^2 - x + 1$:

| x | -∞ | | -1/3 | | 1 | | +∞ |
| :--- | :--- | :- | :--- | :- | :--- | :- | :--- |
| **y'** | | + | 0 | - | 0 | + | |
| **y** | | ↗ | | ↘ | | ↗ | |

**Kết luận:** Dựa vào bảng biến thiên, hàm số đã cho đồng biến trên các khoảng $(-\infty, -1/3)$ và $(1, +\infty)$, và nghịch biến trên khoảng $(-1/3, 1)$.

---
*page 2*

#### **Ví dụ 2**
**Hãy thử xét tính đơn điệu của hàm số $y = x^3$.**

#### **Định lý 2 (Mở rộng)**
> Cho hàm số $y = f(x)$ có đạo hàm trong $(a,b)$.
> *   Nếu $f'(x) \geq 0, \forall x \in (a,b)$ và $f'(x)=0$ chỉ tại một số hữu hạn điểm thì hàm $f$ đồng biến trong $(a,b)$.
> *   Nếu $f'(x) \leq 0, \forall x \in (a,b)$ và $f'(x)=0$ chỉ tại một số hữu hạn điểm thì hàm $f$ nghịch biến trong $(a,b)$.

Trở lại với ví dụ 2, xét tính đơn điệu của hàm số $y = x^3$.

*   Tập xác định: $D = \mathbb{R}$
*   Đạo hàm: $y' = 3x^2 \geq 0, \forall x \in \mathbb{R}$. Dấu "=" xảy ra tại $x=0$.
*   Bảng biến thiên:

| x | -∞ | | 0 | | +∞ |
| :--- | :--- | :- | :--- | :- | :--- |
| **y'** | | + | 0 | + | |
| **y** | | ↗ | | ↗ | |

**Kết luận:** Hàm số $y = x^3$ đồng biến trên $(-\infty, +\infty)$.

---
*page 3*

#### **Ví dụ 3**
**Xét tính đơn điệu của các hàm số:**

a) $y = \frac{1}{3}x^3 + x^2 + x - 3$
*   $y' = x^2 + 2x + 1 = (x+1)^2$. Có $\Delta = 0$. Hàm số đồng biến trên $\mathbb{R}$.

b) $y = x^3 + x^2 + x - 2$
*   $y' = 3x^2 + 2x + 1$. Có $\Delta' = 1^2 - 3 \cdot 1 = -2 < 0$. Hàm số đồng biến trên $\mathbb{R}$.

c) $y= \frac{1}{3}x^3 - 3x^2 - 7x + 2$
*   $y' = x^2 - 6x - 7 = (x+1)(x-7)$. Có $\Delta' = (-3)^2 - 1 \cdot (-7) = 16 > 0$.

---
*page 4*

#### **Ví dụ 4**
**Xét tính đơn điệu của hàm số $y = -x^2 + 2x + 1$.**

*   Tập xác định: $D = \mathbb{R}$
*   Đạo hàm: $y' = -2x + 2 = 0 \Leftrightarrow x = 1$.
*   Đây là một nhị thức bậc nhất.

> #### **Nhắc lại: Dấu của nhị thức bậc nhất**
> Cho $f(x) = ax + b, a \neq 0$.
> *   Nhị thức có nghiệm $x = -b/a$.
> *   **"Phải cùng, trái khác"**: Bên phải nghiệm, $f(x)$ cùng dấu với $a$. Bên trái nghiệm, $f(x)$ trái dấu với $a$.

Trở lại với ví dụ 4, ta có bảng biến thiên của hàm số $y = -x^2 + 2x + 1$:

| x | -∞ | | 1 | | +∞ |
| :--- | :--- | :- | :--- | :- | :--- |
| **y'** | | + | 0 | - | |
| **y** | | ↗ | | ↘ | |

---
*page 5*

### **Dấu của một đa thức**

> *   **Nghiệm của đa thức** $f(x) = a_nx^n + a_{n-1}x^{n-1} + \dots + a_1x + a_0$ là giá trị $x_0$ sao cho $f(x_0) = 0$.
> *   Đa thức $f(x) = (x - a)^n$ có $x = a$ là **nghiệm bội n**.
>
> #### **Quy tắc xét dấu**
> *   Một đa thức **chỉ đổi dấu khi đi qua nghiệm bội lẻ**, và **không đổi dấu khi đi qua nghiệm bội chẵn**.
> *   Dấu của đa thức trong khoảng ngoài cùng bên phải (từ nghiệm lớn nhất đến $+\infty$) luôn **cùng dấu với hệ số cao nhất $a_n$**.

#### **Ví dụ**
Xét dấu đa thức $f(x) = (x + 2)(x - 1)^2(x - 2)^3(x - 4)^5$.

*   Nghiệm: $x=-2$ (bội 1), $x=1$ (bội 2), $x=2$ (bội 3), $x=4$ (bội 5).
*   Hệ số cao nhất là $1 > 0$.
*   Bảng xét dấu:

| x | -∞ | | -2 | | 1 | | 2 | | 4 | | +∞ |
| :--- | :--- | :- | :--- | :- | :-- | :- | :-- | :- | :-- | :- | :--- |
| **f(x)** | | - | 0 | + | 0 | + | 0 | - | 0 | + | |

---
*page 6*

#### **Bài tập**
**Lập bảng xét dấu của đa thức $y' = f'(x) = 4x^3 - 12x + 8$.**

***Hướng dẫn:***
*   Sử dụng máy tính, ta tìm được nghiệm của phương trình $y' = 0$ là $x = 1$ và $x = -2$.
*   Vì phương trình bậc 3 chỉ có 2 nghiệm, phải có một nghiệm kép (bội 2).
*   Vậy $f'(x) = 4(x - 1)(x + 2)^2$ hoặc $f'(x) = 4(x - 1)^2(x + 2)$.
*   Để xác định dạng đúng, ta xét hệ số tự do của $f'(x)$, là 8.
    *   $4(x - 1)(x + 2)^2 = 4(x-1)(x^2+4x+4)$ có hệ số tự do là $4(-1)(4) = -16$.
    *   $4(x - 1)^2(x + 2) = 4(x^2-2x+1)(x+2)$ có hệ số tự do là $4(1)(2) = 8$.
*   Vậy $f'(x) = 4(x - 1)^2(x + 2)$.

> #### **Làm thêm**
> Xét tính đơn điệu của hàm số $y = 3x^4 - 4x^3 - 6x^2 + 3x + 12$.

---
*page 7*

#### **Ví dụ 5 (Đề thi TNPT 2023)**
Cho hàm số $y = f(x)$ có đạo hàm $f'(x) = x^3, \forall x \in \mathbb{R}$. Hàm số đã cho nghịch biến trong khoảng nào dưới đây?
A. $(-\infty, +\infty)$
B. $(-\infty, 1)$
C. $(0, +\infty)$
D. $(-\infty, 0)$

**Lời giải:**
Bảng xét dấu của $f'(x) = x^3$:

| x | -∞ | | 0 | | +∞ |
| :--- | :--- | :- | :--- | :- | :--- |
| **f'(x)** | | - | 0 | + | |
| **f(x)** | | ↘ | | ↗ | |

Hàm số nghịch biến trên $(-\infty, 0)$. Vậy chọn $\boxed{D}$.

> #### **Làm thêm (Đề thi TNPT 2022)**
> Cho hàm số $y = f(x)$ có đạo hàm $f'(x) = x + 1, \forall x \in \mathbb{R}$. Hàm số đã cho nghịch biến trên khoảng nào dưới đây?
> A. $(-\infty, -1)$
> B. $(-\infty, 1)$
> C. $(1, +\infty)$
> D. $(-1, +\infty)$

---
*page 8*

#### **Ví dụ (Đề thi TNPT 2023)**
Hàm số $y = x^4 - 2x^2$ nghịch biến trên khoảng nào dưới đây?
A. $(1, +\infty)$
B. $(-\infty, -1)$
C. $(-1,0)$
D. $(-\infty, 1)$

**Lời giải:**
$y' = 4x^3 - 4x = 4x(x^2 - 1) = 4x(x - 1)(x + 1) = 0$
$\Leftrightarrow x = 0$ hoặc $x = 1$ hoặc $x = -1$.

Bảng biến thiên:

| x | -∞ | | -1 | | 0 | | 1 | | +∞ |
| :--- | :--- | :- | :--- | :- | :--- | :- | :--- | :- | :--- |
| **y'** | | - | 0 | + | 0 | - | 0 | + | |
| **y** | | ↘ | | ↗ | | ↘ | | ↗ | |

Hàm số nghịch biến trên $(-\infty, -1)$ và $(0, 1)$. Vậy chọn $\boxed{B}$.

---
*page 9*

#### **Ví dụ: Hàm phân thức bậc nhất / bậc nhất**
**Xét tính đơn điệu của hàm số: $y = \frac{2x + 1}{x - 3}$.**

> #### **Nhắc lại: Đạo hàm nhanh**
> $$\left( \frac{ax + b}{cx + d} \right)' = \frac{ad - bc}{(cx + d)^2} = \frac{\begin{vmatrix} a & b \\ c & d \end{vmatrix}}{(cx + d)^2}$$

*   Tập xác định: $D = \mathbb{R} \setminus \{3\}$
*   $y' = \frac{2(-3) - 1(1)}{(x - 3)^2} = \frac{-7}{(x - 3)^2} < 0, \quad \forall x \neq 3$
*   Bảng biến thiên:

| x | -∞ | | 3 | | +∞ |
| :--- | :--- | :- | :--- | :- | :--- |
| **y'** | | - | \|\| | - | |
| **y** | | ↘ | \|\| | ↘ | |

(Hai gạch song song `||` chỉ rằng hàm số không xác định tại $x=3$).

---
*page 10*

#### **Ví dụ (Đề thi TNPT 2020)**
Tập hợp tất cả các giá trị thực của tham số m để hàm số $y = \frac{x + 2}{x + m}$ đồng biến trên khoảng $(-\infty, -5)$.
A. $(2, 5]$
B. $[2, 5)$
C. $(2, +\infty)$
D. $(2, 5)$

**Lời giải:**
*   Tập xác định: $D = \mathbb{R} \setminus \{-m\}$
*   $y' = \frac{1 \cdot m - 1 \cdot 2}{(x + m)^2} = \frac{m - 2}{(x + m)^2}$
*   Hàm số đồng biến trên khoảng $(-\infty, -5)$ khi và chỉ khi:
    $$
    \begin{cases}
    y' > 0 \\
    -m \notin (-\infty, -5)
    \end{cases}
    \iff
    \begin{cases}
    m - 2 > 0 \\
    -m \geq -5
    \end{cases}
    \iff
    \begin{cases}
    m > 2 \\
    m \leq 5
    \end{cases}
    \iff 2 < m \leq 5
    $$
Vậy chọn $\boxed{A}$.

> #### **Bài tập (Đề thi TNPT 2018)**
> Có bao nhiêu giá trị nguyên của tham số m để hàm số $y = \frac{x + 2}{x + 5m}$ đồng biến trên khoảng $(-\infty, -10)$?
> A. 2
> B. Vô số
> C. 1
> D. 3

---
*page 11*

#### **Ví dụ: Hàm phân thức bậc hai / bậc nhất**
**Xét tính đơn điệu của hàm số $y = \frac{x^2 - x + 2}{-x + 2}$.**

*   Tập xác định: $D = \mathbb{R} \setminus \{2\}$
*   Đạo hàm:
    $y' = \frac{(-2x+1)(-x+2) - (x^2-x+2)(-1)}{(-x+2)^2} = \frac{-x^2 + 4x}{(-x+2)^2} = 0$
    $\Leftrightarrow -x^2 + 4x = 0 \Leftrightarrow -x(x - 4) = 0 \Leftrightarrow x = 0$ hoặc $x = 4$.
*   Bảng biến thiên:

| x | -∞ | | 0 | | 2 | | 4 | | +∞ |
| :--- | :--- | :- | :- | :- | :--- | :- | :- | :- | :--- |
| **y'** | | - | 0 | + | \|\| | + | 0 | - | |
| **y** | | ↘ | | ↗ | \|\| | ↗ | | ↘ | |

> #### **Bài tập**
> Xét tính đơn điệu của hàm số $y = \frac{x^2 + 3x - 1}{x + 3}$.

---
*page 11a*

#### **Bài tập (Đề thi TNPT 2023)**
Cho hàm số $y = f(x)$ có đạo hàm $f'(x) = x(x-4), \forall x \in \mathbb{R}$. Khẳng định nào dưới đây đúng?
A. $f(4) > f(0)$
B. $f(0) > f(2)$
C. $f(5) > f(6)$
D. $f(4) > f(2)$

**Lời giải:**
Từ $f'(x) = x(x-4)$, ta có bảng biến thiên của $y = f(x)$:

| x | -∞ | | 0 | | 4 | | +∞ |
| :--- | :--- | :- | :--- | :- | :--- | :- | :--- |
| **f'(x)** | | + | 0 | - | 0 | + | |
| **f(x)** | | ↗ | | ↘ | | ↗ | |

*   Hàm số đồng biến trên $(-\infty, 0)$ và $(4, +\infty)$.
*   Hàm số nghịch biến trên $(0, 4)$.
*   Xét các đáp án:
    *   A: $0$ và $4$ nằm trong khoảng nghịch biến. Sai.
    *   B: Vì $0 < 2$ và hàm số nghịch biến trên $(0,4)$, nên $f(0) > f(2)$. Đúng.
    *   C: Vì $4 < 5 < 6$ và hàm số đồng biến trên $(4, +\infty)$, nên $f(5) < f(6)$. Sai.
    *   D: $2$ và $4$ nằm trong khoảng nghịch biến. Sai.

Vậy chọn $\boxed{B}$.

---
*page 12*

#### **Ví dụ: Hàm chứa căn thức**
**Xét tính đơn điệu của hàm số $y = \sqrt{-x^2 + 2x}$.**

*   Hàm số xác định khi: $-x^2 + 2x \geq 0 \Leftrightarrow x(2-x) \geq 0 \Leftrightarrow 0 \leq x \leq 2$.
*   Tập xác định: $D =$.
> #### **Nhắc lại:** $(\sqrt{u})' = \frac{u'}{2\sqrt{u}}$
*   Đạo hàm:
    $y' = \frac{-2x + 2}{2\sqrt{-x^2 + 2x}} = \frac{-x + 1}{\sqrt{-x^2 + 2x}}$.
    $y' = 0 \Leftrightarrow -x + 1 = 0 \Leftrightarrow x = 1$.
*   Bảng biến thiên:

| x | 0 | | 1 | | 2 |
| :--- | :-- | :- | :--- | :- | --: |
| **y'** | \|\| | + | 0 | - | \|\| |
| **y** | | ↗ | | ↘ | |

---
*page 13*

#### **Ví dụ**
**Xét tính đơn điệu của hàm số $y = \sqrt{x - 1} + \sqrt{5 - x}$.**

*   Hàm số xác định khi:
    $\begin{cases} x - 1 \geq 0 \\ 5 - x \geq 0 \end{cases} \Leftrightarrow \begin{cases} x \geq 1 \\ x \leq 5 \end{cases} \Leftrightarrow 1 \leq x \leq 5$.
*   Tập xác định: $D =$.
*   Đạo hàm:
    $y' = \frac{1}{2\sqrt{x - 1}} - \frac{1}{2\sqrt{5 - x}} = \frac{\sqrt{5 - x} - \sqrt{x - 1}}{2\sqrt{(x - 1)(5-x)}}$.
*   $y' = 0 \Leftrightarrow \sqrt{5 - x} = \sqrt{x - 1} \Leftrightarrow 5 - x = x - 1 \Leftrightarrow 2x = 6 \Leftrightarrow x = 3$.
*   Bảng biến thiên:

| x | 1 | | 3 | | 5 |
| :--- | :-- | :- | :--- | :- | --: |
| **y'** | \|\| | + | 0 | - | \|\| |
| **y** | | ↗ | | ↘ | |

---
*page 14*

#### **Ví dụ: Hàm chứa giá trị tuyệt đối**
**Xét tính đơn điệu của hàm số $y = |f(x)| = |x^2 - 2x - 3|$.**

*   **Phương pháp đồ thị:**
    1.  Vẽ đồ thị $(C)$ của hàm số $y = f(x) = x^2 - 2x - 3$.
    2.  Giữ nguyên phần đồ thị $(C)$ nằm phía trên trục hoành ($y \geq 0$).
    3.  Lấy đối xứng phần đồ thị $(C)$ nằm phía dưới trục hoành ($y < 0$) qua trục hoành.
*   Đồ thị $y = x^2 - 2x - 3$ là một parabol có đỉnh $S(1, -4)$ và cắt trục hoành tại $x = -1$ và $x = 3$.
*   Từ đồ thị của $y = |x^2 - 2x - 3|$, ta suy ra:
    *   Hàm số nghịch biến trên $(-\infty, -1)$ và $(1, 3)$.
    *   Hàm số đồng biến trên $(-1, 1)$ và $(3, +\infty)$.

---
*page 15*

#### **Ví dụ**
**Xét tính đơn điệu của hàm số $y = -x^2 + 4|x + 1|$.**

*   Tập xác định: $D = \mathbb{R}$
*   Ta chia trường hợp:
    $y = \begin{cases} -x^2 + 4(x + 1) = -x^2 + 4x + 4 & \text{nếu } x \geq -1 \\ -x^2 - 4(x + 1) = -x^2 - 4x - 4 & \text{nếu } x < -1 \end{cases}$
*   Đạo hàm:
    $y' = \begin{cases} -2x + 4 & \text{nếu } x > -1 \\ -2x - 4 & \text{nếu } x < -1 \end{cases}$
*   $y' = 0 \Rightarrow -2x+4=0 \Rightarrow x=2$ (thỏa mãn $x>-1$) hoặc $-2x-4=0 \Rightarrow x=-2$ (thỏa mãn $x<-1$).
*   Bảng biến thiên:

| x | -∞ | | -2 | | -1 | | 2 | | +∞ |
| :--- | :--- | :- | :--- | :- | :--- | :- | :--- | :- | :--- |
| **y'** | | + | 0 | - | \|\| | + | 0 | - | |
| **y** | | ↗ | | ↘ | | ↗ | | ↘ | |

> #### **Bài tập**
> Xét tính đơn điệu của hàm số $y = \left| x^2 + 3x - 4 \right| + 2x - 1$.