# Tính đơn điệu của hàm số – Lý thuyết và ví dụ

## Định nghĩa  

Cho hàm số $y = f(x)$ xác định trên khoảng $(a,b)$.

- Hàm **đồng biến** trên $(a,b)$ nếu  
  $\forall x_1,x_2\in(a,b):\;x_1<x_2\;\Rightarrow\;f(x_1)<f(x_2).$  
- Hàm **nghịch biến** trên $(a,b)$ nếu  
  $\forall x_1,x_2\in(a,b):\;x_1<x_2\;\Rightarrow\;f(x_1)>f(x_2).$  

---

## Định lý 1  

Cho $y=f(x)$ có đạo hàm trên $(a,b)$.

1. Nếu $f'(x)>0,\;\forall x\in(a,b)$ thì $f$ đồng biến trên $(a,b).$  
2. Nếu $f'(x)<0,\;\forall x\in(a,b)$ thì $f$ nghịch biến trên $(a,b).$  

---

### Ví dụ 1  

Xét $y = x^{3}-x^{2}-x+1.$

- **TXĐ**: $D=\mathbb R.$
- **Đạo hàm**: $y' = 3x^{2}-2x-1.$
  $y'=0 \iff 3x^{2}-2x-1=0 \iff x_{1}=1,\;x_{2}=-\dfrac13.$

Bảng biến thiên  

|  x  | $-\infty$ |             | $-\dfrac13$ |            | 1 |            | $+\infty$ |
|-----|-----------|-------------|-------------|------------|---|------------|-----------|
| $y'$|           |    +        |      0      |     –      | 0 |     +      |           |
| $y$ |           | $\nearrow$  |             | $\searrow$ |   | $\nearrow$ |           |

Kết luận  
- Đồng biến trên $(-\infty,-\dfrac13)\cup(1,+\infty).$  
- Nghịch biến trên $(-\dfrac13,1).$  

---

### Ví dụ 2  

$y = x^{3} \quad\Rightarrow\quad y' = 3x^{2}\ge0,\;\forall x$  

⇒ Hàm **đồng biến** trên $\mathbb R.$

---

## Nhắc lại – Dấu của tam thức bậc hai  

Cho $f(x)=ax^{2}+bx+c,\;a\neq0.$

| Tình huống                    | Biện luận về dấu của $f(x)$ |
|-------------------------------|-----------------------------|
| $\Delta>0$  (2 nghiệm $x_1<x_2$) | $f$ trái dấu $a$ trên $(x_1,x_2)$, cùng dấu $a$ ngoài khoảng đó |
| $\Delta=0$ (nghiệm kép) | $f$ cùng dấu $a$, bằng 0 tại nghiệm kép |
| $\Delta<0$ (vô nghiệm) | $f$ luôn cùng dấu $a$ |

---

### Ví dụ 3 — 3 hàm bậc ba  

| Trường hợp | Hàm số $y$ | $y'$ | $\Delta$ | Nhận xét |
|------------|------------|------|----------|----------|
| a) | $\dfrac13x^{3}+x^{2}+x-3$ | $(x+1)^{2}$ | $0$ | Luôn $\ge0$ ⇒ **đồng biến** |
| b) | $x^{3}+x^{2}+x-2$ | $3x^{2}+2x+1$ | $<0$ | Luôn $>0$ ⇒ **đồng biến** |
| c) | $\dfrac13x^{3}-3x^{2}-7x+2$ | $(x+1)(x-7)$ | $>0$ | Đổi dấu tại $x=-1,\,7$ |

---

### Ví dụ 4  

$y=-x^{2}+2x+1,\qquad y'=-2x+2=0\iff x=1.$

|  x  | $-\infty$ |     | 1 |     | $+\infty$ |
|-----|-----------|-----|---|-----|-----------|
| $y'$|           |  +  | 0 |  – |           |
| $y$ |           | $\nearrow$ | | $\searrow$ | |

---

## Nhắc lại – Dấu của nhị thức bậc nhất  

Đối với $f(x)=ax+b,\;a\neq0:$  
- Khi $x>-b/a$: $f(x)$ cùng dấu $a$.  
- Khi $x<-b/a$: $f(x)$ trái dấu $a$.

---

## Dấu của đa thức  

Đa thức $f(x)=a_nx^{n}+…+a_0$ chỉ **đổi dấu** tại nghiệm **bội lẻ**; nghiệm bội chẵn giữ nguyên dấu.  

---

### Ví dụ – đa thức có nhiều bội  

$f(x)=(x+2)(x-1)^{2}(x-2)^{3}(x-4)^{5}.$

|  x  | $-\infty$ |     | -2 |     | 1 |     | 2 |     | 4 |     | $+\infty$ |
|-----|-----------|-----|----|-----|---|-----|---|-----|---|-----|-----------|
| $f$ |           |  –  | 0  |  +  | 0 |  +  | 0 |  – | 0 |  +  |           |

---

### Bài tập  

Lập bảng dấu của $y' = 4x^{3}-12x+8=4(x-1)^{2}(x+2).$  

---

### Ví dụ 5 (TNPT 2023)  

$f'(x)=x^{3}.$

| x | $-\infty$ |   | 0 |   | $+\infty$ |
|---|-----------|---|---|---|-----------|
| $f'(x)$ |     | – | 0 | + |           |
| $f(x)$  |     | $\searrow$ | | $\nearrow$ | |

Hàm **nghịch biến** trên $(-\infty,0).$  

---

### Ví dụ – hàm hữu tỉ  

$y=\frac{2x+1}{x-3},\quad D=\mathbb R\setminus\{3\}.$

$y'=\frac{-7}{(x-3)^2}<0$

| x | $-\infty$ | 3 | $+\infty$ |
|---|-----------|---|-----------|
| $y'$ | – | ∥ | – |
| $y$  | $\searrow$ | ∥ | $\searrow$ |

(Kí hiệu ∥: gián đoạn.)

---

### Ví dụ – căn thức  

$y=\sqrt{-x^{2}+2x},\;D=[0,2].$  
$y'=\frac{-2x+2}{2\sqrt{-x^{2}+2x}}=0\iff x=1.$

| x | 0 | 1 | 2 |
|---|---|---|---|
| $y'$ | ∥ | + | 0 | – | ∥ |
| $y$  | ∥ | $\nearrow$ | | $\searrow$ | ∥ |

---

### Ví dụ – tổng hai căn  

$y=\sqrt{x-1}+\sqrt{5-x},\;D=[1,5].$

$y'=\frac{1}{2\sqrt{x-1}}-\frac{1}{2\sqrt{5-x}}
     =\frac{\sqrt{5-x}-\sqrt{x-1}}{2\sqrt{(x-1)(5-x)}}.$

- $y'>0\iff x<3$  
- $y'=0\iff x=3$  

---

### Ví dụ – giá trị tuyệt đối  

$y = |x^{2}-2x-3|.$

- Đồng biến: $(-1,1)\cup(3,+\infty).$  
- Nghịch biến: $(-\infty,-1)\cup(1,3).$  

---

### Ví dụ – trị tuyệt đối lồng  

$y=-x^{2}+4|x+1|,\quad
y=
\begin{cases}
 -x^{2}+4x+4,&x\ge-1,\\
 -x^{2}-4x-4,&x<-1.
\end{cases}$

Bảng biến thiên (các mốc $x=-2,-1,2$):

| x | $-\infty$ | | -2 | | -1 | | 2 | | $+\infty$ |
|---|-----------|-----|----|----|----|----|----|----|-----------|
| $y'$ |   | + | 0 | – | ∥ | + | 0 | – | |
| $y$  |   | $\nearrow$ | | $\searrow$ | | $\nearrow$ | | $\searrow$ | |

---

## Bài tập tự luyện  

1. Xét $y=\dfrac{x^{2}+3x-1}{x+3}.$  
2. Cho $f'(x)=x(x-4).$ Chọn khẳng định đúng.  
3. Xét $y=\sqrt{x-1}+\sqrt{5-x}$ (đã giải mẫu).  
4. Xét $y=\bigl|x^{2}+3x-4\bigr|+2x-1.$  

> Hoàn thiện bảng biến thiên và kết luận tính đơn điệu.

---

## Phụ lục – Một số câu trắc nghiệm THPT  

1. Với $f'(x)=x+1$, hàm nghịch biến trên khoảng nào?  
2. $y=x^{4}-2x^{2}$ nghịch biến trên đoạn …  
3. Điều kiện $m$ để $y=\dfrac{x+2}{x+m}$ đồng biến trên $(-\infty,-5)$ …  
4. Bao nhiêu giá trị nguyên của $m$ để $y=\dfrac{x+2}{x+5m}$ đồng biến trên $(-\infty,-10)$?  

*(Đề TNPT 2018–2023, giữ nguyên số câu & mã đề).*  

---