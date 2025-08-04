# Tính đơn điệu của hàm số – Lý thuyết và ví dụ

## Tính đơn điệu của hàm số

### Định nghĩa  
Cho hàm số $y = f(x)$ xác định trong $(a,b)$  

- Hàm số $y = f(x)$ **đồng biến** trong $(a,b)$ khi  
  $\forall x_1, x_2 \in (a,b):\; x_1 < x_2 \implies f(x_1) < f(x_2)$

- Hàm số $y = f(x)$ **nghịch biến** trong $(a,b)$ khi  
  $\forall x_1, x_2 \in (a,b):\; x_1 < x_2 \implies f(x_1) > f(x_2)$

### Định lý 1  
Cho hàm số $y = f(x)$ có đạo hàm trong $(a,b)$

a) Nếu $f'(x) > 0,\; \forall x \in (a,b)$ thì hàm $f$ đồng biến trong $(a,b)$  
b) Nếu $f'(x) < 0,\; \forall x \in (a,b)$ thì hàm $f$ nghịch biến trong $(a,b)$

---

## Ví dụ 1  
Xét tính đơn điệu của hàm số (tìm các khoảng đồng biến (tăng) và nghịch biến (giảm))  
$y = x^3 - x^2 - x + 1$

- Tập xác định: $D = \mathbb{R}$  
- Đạo hàm: $y' = 3x^2 - 2x - 1$

Đây là một tam thức bậc hai, có 2 nghiệm phân biệt  
$x_1 = 1$ và $x_2 = -\dfrac{1}{3}$

#### Nhắc lại  
Dấu của tam thức bậc hai $f(x) = ax^2 + bx + c,\; a \neq 0$

a) Nếu tam thức có 2 nghiệm phân biệt $x_1 < x_2$ ($\Delta>0$)  
   • Trong khoảng $(x_1,x_2)$: dấu trái với dấu của $a$  
   • Ngoài $(-\infty,x_1)\cup(x_2,+\infty)$: dấu cùng dấu với $a$

b) Nếu có nghiệm kép $x_0$ ($\Delta=0$) → tam thức cùng dấu với $a$, chỉ bằng 0 tại $x_0$

c) Nếu vô nghiệm ($\Delta<0$) → tam thức luôn cùng dấu với $a$

#### Bảng biến thiên của $y = x^3 - x^2 - x + 1$

$$
\begin{array}{c|cccccc}
x   & -\infty &       & -\tfrac13 &       & 1 &       & +\infty \\ \hline
y'  &         & + & 0 & - & 0 & + \\
y   &         & \nearrow &   & \searrow &   & \nearrow
\end{array}
$$

Kết luận:  
Hàm đồng biến trên $\bigl(-\infty,-\tfrac13\bigr)\cup(1,+\infty)$  
và nghịch biến trên $\bigl(-\tfrac13,1\bigr)$.

---

## page 1

---

## Ví dụ 2  
Hãy thử xét tính đơn điệu của $y = x^3$?

### Định lý 2  
Cho hàm số $y = f(x)$ có đạo hàm trong $(a,b)$

a) Nếu $f'(x)\ge0,\;\forall x\in(a,b)$ (dấu bằng có thể xảy ra tại một số điểm)  
   → $f$ đồng biến trên $(a,b)$

b) Nếu $f'(x)\le0,\;\forall x\in(a,b)$  
   → $f$ nghịch biến trên $(a,b)$

Trở lại ví dụ 2:  
$y = x^3,\; D=\mathbb{R}$

$$
y' = 3x^2 \ge 0,\; \forall x \in \mathbb{R}
$$

⇒ Hàm đồng biến trên $(-\infty,+\infty)$.

---

## Ví dụ 3  
Xét tính đơn điệu của các hàm:

a) $y = \dfrac13x^3 + x^2 + x - 3$  
   $y' = x^2 + 2x + 1 = (x+1)^2$ ($\Delta=0$)

b) $y = x^3 + x^2 + x - 2$  
   $y' = 3x^2 + 2x + 1$ ($\Delta<0$)

c) $y = \dfrac13x^3 - 3x^2 - 7x + 2$  
   $y' = x^2 - 6x - 7 = (x+1)(x-7)$ ($\Delta>0$)

---

## page 2

---

## Ví dụ 4  
Xét tính đơn điệu của $y = -x^2 + 2x + 1$

- $D = \mathbb{R}$  
- $y' = -2x + 2 = 0 \iff x=1$

#### Nhắc lại  
Dấu của nhị thức $f(x)=ax+b,\; a\neq0$

- Nghiệm: $x=-\dfrac{b}{a}$  
- Vùng lớn hơn nghiệm: $(-b/a,+\infty)$ → cùng dấu với $a$  
- Vùng nhỏ hơn nghiệm: $(-\infty,-b/a)$ → trái dấu với $a$

#### Bảng biến thiên

$$
\begin{array}{c|ccccc}
x   & -\infty && 1 && +\infty \\ \hline
y'  &         & + & 0 & - \\
y   &         & \nearrow && \searrow
\end{array}
$$

---

## page 3

---

## Dấu của một đa thức  

Nghiệm của đa thức $f(x) = a_nx^n + a_{n-1}x^{\,n-1} + \dots + a_1x + a_0$ là giá trị $x_0$ sao cho $f(x_0)=0$.

- Đa thức $(x-a)^n$ có $x=a$ là nghiệm bội $n$.  
- Ví dụ: $f(x) = (x-1)(x-2)^3$ có $x=1$ (bội 1) và $x=2$ (bội 3).

Một đa thức chỉ đổi dấu tại các nghiệm bội lẻ; tại nghiệm bội chẵn không đổi dấu.  

Do đó, muốn biết dấu của đa thức chỉ cần xét dấu trong 1 khoảng giữa hai nghiệm liên tiếp, rồi suy ra các khoảng còn lại dựa vào số bội chẵn/lẻ.

- Nếu $x=0$ không phải nghiệm của $f(x)$ → tính $f(0)$ để xác định dấu của khoảng chứa 0.  
- Nếu $x=0$ là nghiệm → lưu ý: vùng sau cùng ($x$ → +∞) luôn cùng dấu với hệ số cao nhất $a_n$.

### Ví dụ  
Đa thức $f(x) = (x+2)(x-1)^2(x-2)^3(x-4)^5$

Bảng xét dấu:

$$
\begin{array}{c|cccccc}
x & -\infty & & -2 & & 1 & & 2 & & 4 & & +\infty \\ \hline
f(x) &  & - & 0 & + & 0 & + & 0 & - & 0 & +
\end{array}
$$

(vì $f(0) = 2(-2)^3(-4)^5 > 0$)

### Bài tập  
Lập bảng xét dấu của $y' = f'(x) = 4x^3 - 12x + 8$  

#### Hướng dẫn  
- Giải $y'=0$: $x=1$ hoặc $x=-2$ (phải có một nghiệm kép).  
- So sánh hệ số tự do 8 ⇒ $f'(x)=4(x-1)^2(x+2)$.

### Làm thêm  
Xét tính đơn điệu của $y = 3x^4 - 4x^3 - 6x^2 + 3x + 12$.

---

## page 4

---

## Ví dụ 5  
Cho $y=f(x)$ với $f'(x)=x^3,\; \forall x\in\mathbb{R}$.  
Hàm số nghịch biến trên khoảng nào?

- A. $(-\infty,+\infty)$  
- B. $(-\infty,1)$  
- C. $(0,+\infty)$  
- D. $(-\infty,0)$

(Đề thi TNPT 2023)

**Lời giải**

$$
\begin{array}{c|ccccc}
x & -\infty && 0 && +\infty \\ \hline
f'(x) & & - & 0 & + \\
f(x)  & & \searrow && \nearrow
\end{array}
$$

Chọn **D**.

### Làm thêm  
Cho $f'(x)=x+1$. Hàm nghịch biến trên khoảng nào?

- A. $(-\infty,-1)$  
- B. $(-\infty,1)$  
- C. $(1,+\infty)$  
- D. $(-1,+\infty)$

(Đề TNPT 2022)

---

## page 5

---

### Ví dụ  
Hàm $y = x^4 - 2x^2$ nghịch biến trên khoảng nào?

- A. $(1,+\infty)$  
- B. $(-\infty,-1)$  
- C. $(-1,0)$  
- D. $(-\infty,1)$

(Đề TNPT 2023)

**Lời giải**

$$
y' = 4x^3 - 4x = 4x(x^2-1)=4x(x-1)(x+1)=0
$$

$$
\iff x = 0,\; x=1,\; x=-1
$$

$$
\begin{array}{c|ccccccc}
x & -\infty && -1 && 0 && 1 && +\infty \\ \hline
y' & & - & 0 & + & 0 & - & 0 & + \\
y  & & \searrow && \nearrow && \searrow && \nearrow
\end{array}
$$

Chọn **B**.

---

## page 6

---

## Ví dụ  
Xét tính đơn điệu của $y = \dfrac{2x+1}{x-3}$

Nhắc lại:  
$$
\left(\frac{u}{v}\right)'=\frac{u'v - uv'}{v^{2}}
$$

Công thức nhanh:

$$
\left(\frac{ax+b}{cx+d}\right)' =
\frac{ad-bc}{(cx+d)^2}=
\frac{\begin{vmatrix}a&b\\c&d\end{vmatrix}}{(cx+d)^2}
$$

- $D = \mathbb{R}\setminus\{3\}$

$$
y' = \frac{-6-1}{(x-3)^2}=\frac{-7}{(x-3)^2}<0,\;\forall x\neq3
$$

Bảng biến thiên

$$
\begin{array}{c|ccc}
x & -\infty & 3 & +\infty \\ \hline
y' & - & || & - \\
y  & \searrow & || & \searrow
\end{array}
$$

(Hai gạch song song tại $x=3$ chỉ hàm không xác định.)

---

## page 7

---

## Ví dụ  
Tập hợp tất cả $m$ để $y=\dfrac{x+2}{x+m}$ đồng biến trên $(-\infty,-5)$

- A. $(2,5]$  
- B. $[2,5)$  
- C. $(2,+\infty)$  
- D. $(2,5)$

(Đề TNPT 2020)

**Lời giải**

- $D=\mathbb{R}\setminus\{-m\}$  
- $y'=\dfrac{m-2}{(x+m)^2}$

$$
\begin{aligned}
&y' > 0 \text{ trên }(-\infty,-5)\\
\iff &\begin{cases}
m-2 > 0\\
-m \notin(-\infty,-5)
\end{cases}
\iff
\begin{cases}
m>2\\
-m\ge-5
\end{cases}
\iff
\begin{cases}
m>2\\
m\le5
\end{cases}
\end{aligned}
$$

Chọn **A**.

### Bài tập  
Có bao nhiêu giá trị nguyên của $m$ để $y=\dfrac{x+2}{x+5m}$ đồng biến trên $(-\infty,-10)$?

A. 2  B. Vô số  C. 1  D. 3  
(Đề TNPT 2018)

---

## page 8

---

## Ví dụ  
Xét tính đơn điệu của $y = \dfrac{x^{2}-x+2}{-x+2}$

- $D=\mathbb{R}\setminus\{2\}$

Công thức đạo hàm nhanh:

$$
\left(\frac{ax^{2}+bx+c}{a_{1}x+b_{1}}\right)' =
\frac{aa_{1}x^{2}+2ab_{1}x+
\begin{vmatrix}b&c\\a_{1}&b_{1}\end{vmatrix}}
{(a_{1}x+b_{1})^{2}}
$$

$$
y'=\frac{-x^{2}+4x}{(-x+2)^{2}}=0
\iff x(x-4)=0
\iff x=0 \text{ hoặc } x=4
$$

Bảng biến thiên

$$
\begin{array}{c|cccccc}
x & -\infty && 0 && 2 && 4 && +\infty \\ \hline
y' & & - & 0 & + & || & + & 0 & - \\
y  & & \searrow && \nearrow & || & \nearrow && \searrow
\end{array}
$$

### Bài tập  
Xét tính đơn điệu của $y=\dfrac{x^{2}+3x-1}{x+3}$.

---

## page 9

---

### Bài tập  
Cho $f'(x)=x(x-4),\;\forall x\in\mathbb{R}$. Khẳng định nào đúng?

- A. $f(4)>f(0)$  
- B. $f(0)>f(2)$  
- C. $f(5)>f(6)$  
- D. $f(4)>f(2)$

(Đề TNPT 2023 – câu 33 Mã 401)

Bảng biến thiên:

$$
\begin{array}{c|cccccc}
x & -\infty && 0 && 4 && +\infty \\ \hline
f'(x) & & + & 0 & - & 0 & + \\
f(x)  & & \nearrow && \searrow && \nearrow
\end{array}
$$

Hàm đồng biến trên $(-\infty,0)\cup(4,+\infty)$, nghịch biến trên $(0,4)$.  
Chọn **B**.

---

## page 10

---

## Ví dụ  
Xét tính đơn điệu của $y = \sqrt{-x^{2}+2x}$

Hàm xác định khi  
$$
-x^{2}+2x \ge 0 \iff 0\le x\le2
$$
$D=[0,2]$

Nhắc lại: $(\sqrt{u})'=\dfrac{u'}{2\sqrt{u}}$

$$
y'=\frac{-2x+2}{2\sqrt{-x^{2}+2x}}=0 \iff x=1
$$

Bảng biến thiên

$$
\begin{array}{c|ccccc}
x & & 0 && 1 && 2 & \\ \hline
y' & //// & || & + & 0 & - & || & //// \\
y  & //// & | & \nearrow && \searrow & | & ////
\end{array}
$$

---

## page 11

---

## Ví dụ  
Xét tính đơn điệu của $y = \sqrt{x-1} + \sqrt{5-x}$

Điều kiện:  
$$
\begin{cases}
x-1\ge0\\
5-x\ge0
\end{cases}
\iff 1\le x\le5
$$

$$
y' = \frac{1}{2\sqrt{x-1}} - \frac{1}{2\sqrt{5-x}}
      = \frac{\sqrt{5-x}-\sqrt{x-1}}{2\sqrt{(x-1)(5-x)}}
$$

$$
\begin{aligned}
y'&>0 \iff \sqrt{5-x}>\sqrt{x-1} \iff 5-x> x-1 \iff x<3\\
y'&=0 \iff x=3
\end{aligned}
$$

Bảng biến thiên

$$
\begin{array}{c|ccccc}
x & & 1 && 3 && 5 & \\ \hline
y' & //// & || & + & 0 & - & || & //// \\
y  & //// & | & \nearrow && \searrow & | & ////
\end{array}
$$

---

## page 12

---

## Ví dụ  
Xét tính đơn điệu của $y = |f(x)| = |x^{2}-2x-3|$

Đặt $f(x)=x^{2}-2x-3$

$$
h(x)=|f(x)| =
\begin{cases}
f(x), & f(x)\ge0\\
-f(x), & f(x)<0
\end{cases}\tag{*}
$$

Gọi $(C)$ là đồ thị $y=f(x)$; $(C')$ là $y=h(x)$.

- Phần $(C)$ nằm **trên** trục hoành ($f(x)\ge0$) → trùng với $(C')$  
- Phần $(C)$ nằm **dưới** trục hoành ($f(x)<0$) → đối xứng qua trục hoành

Parabol $y=f(x)$ có đỉnh $S(1,-4)$, cắt trục hoành tại $x=-1$ và $x=3$.

Suy ra đồ thị $y=h(x)$:

Hàm $y=h(x)$  

- nghịch biến trên $(-\infty,-1)\cup(1,3)$  
- đồng biến trên $(-1,1)\cup(3,+\infty)$

---

## page 13

---

## Ví dụ  
Xét tính đơn điệu của $y = -x^{2} + 4|x+1|$

$$
y =
\begin{cases}
-x^{2}+4x+4, & x\ge-1\\
-x^{2}-4x-4, & x<-1
\end{cases}
\quad\Longrightarrow\quad
y' =
\begin{cases}
-2x+4, & x\ge-1\\
-2x-4, & x<-1
\end{cases}
$$

Bảng biến thiên

$$
\begin{array}{c|cccccc}
x & -\infty && -2 && -1 && 2 && +\infty \\ \hline
y' & & + & 0 & - & || & + & 0 & - \\
y  & & \nearrow && \searrow & & \nearrow && \searrow
\end{array}
$$

### Bài tập  
Xét tính đơn điệu của $y=\bigl|x^{2}+3x-4\bigr| + 2x - 1$.

---

## page 14

---

Beedemy  

Giới thiệu  •  Khoá học  •  Bài viết  •  Liên hệ  

Quyền riêng tư và điều khoản  
- Điều khoản  
- Quyền riêng tư