# Vector trong không gian. Tọa độ trong không gian - Lý thuyết và ví dụ

Chương II: Vector và hệ trục tọa độ trong không gian

## §1. Vector trong không gian

- Các khái niệm: vector, vector cùng phương, phép cộng hai vector trong không gian hoàn toàn giống với vector trong mặt phẳng đã học ở lớp 10.

> **Chú ý quy ước:** Vector không ($\vec{0}$: là vector có điểm gốc và điểm ngọn trùng nhau) cùng phương với mọi vector.

- Các quy tắc ba điểm (tam giác), quy tắc hình bình hành về cộng 2 vector trong mặt phẳng vẫn còn đúng với vector trong không gian.

### 1. Quy tắc tam giác

Cho tam giác $\triangle ABC$ tùy ý, ta có:
$
\vec{AB} + \vec{BC} = \vec{AC}
$
$
\vec{AC} + \vec{CB} = \vec{AB}
$

- Ta có thể áp dụng quy tắc tam giác để phân tích một vector thành tổng của nhiều vector

**Ví dụ:**
$
\vec{MN} = \vec{MA} + \vec{AB} + \vec{BC} + \vec{CN}.
$

### 2. Quy tắc hình bình hành

Cho hình bình hành $ABCD$, gọi $O$ là giao điểm của 2 đường chéo, ta có:
$
\vec{AB} + \vec{AD} = \vec{AC} = 2\vec{AO}
$
$
\vec{DA} + \vec{DC} = \vec{DB} = 2\vec{DO}
$

* Cho tam giác $\triangle ABC$, gọi $G$ là trọng tâm của $\triangle ABC$, ta luôn có:
  - $\vec{GA} + \vec{GB} + \vec{GC} = \vec{0}$
* Gọi $M$ là một điểm tùy ý trong không gian, ta luôn có:
  - $\vec{MA} + \vec{MB} + \vec{MC} = 3 \vec{MG}$
  
Vì
$
\vec{MA} + \vec{MB} + \vec{MC} = (\vec{MG} + \vec{GA}) + (\vec{MG} + \vec{GB}) + (\vec{MG} + \vec{GC})\\
= 3 \vec{MG} + (\vec{GA} + \vec{GB} + \vec{GC})\\
= 3 \vec{MG} + \vec{0}\\
= 3 \vec{MG}
$

- $\vec{MA} + \vec{MB} = 2 \vec{MI}$, với $I$ là trung điểm của $AB$

### 3. Quy tắc hình hộp

Cho hình hộp $ABCD.A_1B_1C_1D_1$, ta có:
- $\vec{AB} + \vec{AD} + \vec{AA_1} = \vec{AC} + \vec{AA_1} = \vec{AC_1}$
- $\vec{BA} + \vec{BD} + \vec{BC} = \vec{BD_1}$
- $\vec{CA_1} = \vec{CB} + \vec{CD} + \vec{CC_1}$
- Gọi $G$ là trọng tâm của $\triangle BDA_1$, ta có:
  $
  \vec{AB} + \vec{AD} + \vec{AA_1} = 3 \vec{AG}
  $
  
Mặt khác:
$
\vec{AB} + \vec{AD} + \vec{AA_1} = \vec{AG}
$

Suy ra:
$
\vec{AC_1} = 3 \vec{AG}
$

Vậy $A$, $G$, $C_1$ thẳng hàng

---

### 4. Sự đồng phẳng của các vector

**Định nghĩa**:  
Ba vector gọi là đồng phẳng khi ba giá của chúng cùng song song với một mặt phẳng.

- Muốn biết 3 vector nào đó có đồng phẳng hay không, nên biểu diễn lại 3 vector đó có cùng gốc. Khi đó, 3 vector này đồng phẳng khi và chỉ khi 3 giá của chúng cùng nằm trong một mặt phẳng.

**Định lý**:  
Nếu $\vec{a}, \vec{b}, \vec{c}$ là 3 vector không đồng phẳng thì với mọi vector $\vec{d}$ bất kỳ, tồn tại duy nhất các số $m, n, p \in \mathbb{R}$ sao cho:
$
\vec{d} = m \vec{a} + n \vec{b} + p \vec{c}
$

- $\vec{d} = \vec{OM} = \vec{ON} + \vec{OC} = \vec{OA} + \vec{OB} + \vec{OC} = m \vec{a} + n \vec{b} + p \vec{c}$

Nói cách khác: Nếu $\vec{a}, \vec{b}, \vec{c}$ là 3 vector không đồng phẳng thì một vector bất kỳ đều có thể biểu diễn theo 3 vector $\vec{a}, \vec{b}, \vec{c}$ và cách biểu diễn đó là duy nhất.

---

**Bài tập:**

Cho hình lăng trụ tam giác $ABC.A'B'C'$ có: $\vec{AA'} = \vec{a}, \vec{AB} = \vec{b}, \vec{AC} = \vec{c}$.

Hãy biểu diễn các vector sau đây qua các vector $\vec{a}, \vec{b}, \vec{c}$

**Đáp án:**
- a) $\vec{BC'}$

  Để biểu diễn $\vec{BC'}$ theo $\vec{a}, \vec{b}, \vec{c}$ có thể đi từ $B$ đến $C'$ bằng những đoạn thẳng cùng phương với một trong ba vector $\vec{a}, \vec{b}, \vec{c}$.
  
  $
  \vec{BC'} = \vec{BA} + \vec{AA'} + \vec{A'C'} = -\vec{b} + \vec{a} + \vec{c}
  $

- b) $\vec{MC'}$ với $M$ là trung điểm của $BC$.

  Gọi $N$ là trung điểm của đoạn $AB$, Ta có:
  $
  \vec{MC'} = \vec{MN} + \vec{NA} + \vec{AA'} + \vec{A'C'}\\
  = \frac{-1}{2} \vec{c} - \frac{1}{2} \vec{b} + \vec{a} + \vec{c}\\
  = \vec{a} - \frac{1}{2} \vec{b} + \frac{1}{2} \vec{c}
  $

- c) $\vec{NP}$ với $P$ là trung điểm của $B'C'$:  
  *Gợi ý:* Gọi $Q$ là trung điểm của $A'B'$  
  $
  \vec{NP} = \vec{NQ} + \vec{QP} = \vec{a} + \frac{1}{2} \vec{c}
  $

---

### 5. Tích vô hướng của hai vector trong không gian

Tích vô hướng của 2 vector trong không gian được định nghĩa như tích vô hướng của 2 vector trong mặt phẳng.

Cho $\vec{a}, \vec{b}$ là 2 vector tùy ý. Tích vô hướng của 2 vector $\vec{a}$ và $\vec{b}$, ký hiệu $\vec{a} \, \text{.} \, \vec{b}$, được xác định như sau:
$
\vec{a} \, \text{.} \, \vec{b} = |\vec{a}| \, . \, |\vec{b}| \, \cos(\widehat{\vec{a}, \vec{b}})
$
với $\widehat{\vec{a}, \vec{b}}$ là góc tạo bởi 2 vector ($\vec{a}$ và $\vec{b}$)

- $\vec{a} \perp \vec{b} \iff \vec{a} \, \text{.} \, \vec{b} = 0$

**Bài tập:**

Cho tứ diện $ABCD$ có $AB \perp CD$, $AC \perp BD$. Chứng minh: $AD \perp BC$.

**Đáp án:**
- Ta có:
  $
  \vec{AD} .\vec{BC} = (\vec{AB} + \vec{BD}) (\vec{BD} + \vec{DC})\\
  = \vec{AB} . \vec{BD} + \vec{AB} . \vec{DC} + \vec{BD} . \vec{BD} + \vec{BD} . \vec{DC}
  $
  (Vì $AB \perp CD$) $\Rightarrow \vec{AB}. \vec{DC} = 0$
  
  $
  = \vec{AB} . \vec{BD} + \vec{BD} . \vec{BD} + \vec{BD} . \vec{DC}
  $
  $
  = \vec{BD} (\vec{AB} + \vec{BD} + \vec{DC}) = \vec{BD} . \vec{AC} = 0
  $
  (**đpcm**) (Vì $AC \perp BD$)

---

## Tọa độ của điểm và vector trong không gian

### I. Tọa độ của điểm và vector

#### 1. Hệ trục tọa độ Descartes

- $Ox \perp Oy \perp Oj \perp Ox$
- $|\vec{i}| = |\vec{f}| = |\vec{k}| = 1$
- $Ox$: trục hoành
- $Oy$: trục tung
- $Oj$: trục cao
- Quy tắc vặn nút chai (hệ tọa độ thuận)

#### 2. Tọa độ của một điểm trong không gian

- $\vec{OM} = \vec{OE} + \vec{OF} + \vec{OK}$
- $= x\vec{i} + y\vec{f} + j\vec{k}$
- $M (x; y; j)$ hay $M = (x; y; j)$

**Lưu ý!**
- $ME \perp Ox$, $MF \perp Oy$, $MK \perp Oj$
- $M \in \text{mp}(Oxy) \iff z_M = 0$
- $M \in \text{mp}(Oxj) \iff y_M = 0$
- $M \in \text{mp}(Oyj) \iff x_M = 0$

**Ví dụ:**  
Xác định các điểm $M(1, 0, 2)$, $N(0, -2, 1)$, $Q(0, 0, 3)$, $P(2, 3, 4)$ trong không gian $Oxyj$.

---

**Bài tập:**

Trong không gian $Oxyz$, cho điểm $M(1,2,3)$:

a) Xác định tọa độ điểm $M_1$, hình chiếu vuông góc của $M$ xuống $mp(Oxy)$:

b) _______________ $M_2$ _______________ $mp(Oyz)$.

c)_______________ $M_3$ _______________ Ox.

d)_______________ $M_4$ _______________ Oz.

e) Xác định tọa độ điểm $M_5$ đối xứng của $M$ qua $mp(Oxy)$:

f)________________ $M_6$ ________________ $mp(Oyz)$.

g)________________ $M_7$ ________________ Ox.

h)________________ $M_8$ ________________ Oz.

**Đáp án:**
- a) $M_1 (1, 2, 0)$
- b) $M_2 (0, 2, 3)$
- c) $M_3 (1, 0, 0)$
- d) $M_4 (0, 2, 0)$
- e) $M_5 (1, 2, -3)$
- f) $M_6 (-1, 2, 3)$
- g) $M_7 (1, -2, -3)$
- h) $M_8 (-1, -2, 3)$

---

#### 3. Tọa độ của vector

- $\vec{a} = a_1 \vec{i} + a_2 \vec{j} + a_3 \vec{k} \iff \vec{a} = (a_1; a_2; a_3)$ hoặc $\vec{a} = (a_1; a_2; a_3)$
- $\vec{a} = (a_1, a_2, a_3) \perp Oz \iff a_3 = 0$
- $\vec{a} = (a_1, a_2, a_3) \perp Oy \iff a_2 = 0$

**Ví dụ:**
- $\vec{a} = (1,0,3) \implies \vec{a} \perp Oy$
- $\vec{b} = (0,2,0) \implies 
\begin{cases}
  \vec{b} \perp Ox \\
  \vec{b} \perp Oz
\end{cases} 
\implies \vec{b} \perp \text{mp} (Oxz)
\implies \vec{b} \parallel Oy
$

---

### II. Biểu thức tọa độ của các phép toán vector

Cho $\vec{a} = (a_1, a_2, a_3)$, $\vec{b} = (b_1, b_2, b_3)$:

- a) $\vec{a} + \vec{b} = (a_1 + b_1, a_2 + b_2, a_3 + b_3)$
- b) $\vec{a} - \vec{b} = (a_1 - b_1, a_2 - b_2, a_3 - b_3)$
- c) $\forall k \in \mathbb{R}, \, k \vec{a} = (k a_1, k a_2, k a_3)$
- d) $\vec{a} = \vec{b} \iff
\begin{cases}
a_1 = b_1 \\
a_2 = b_2 \\
a_3 = b_3
\end{cases}
$
- e) $\vec{a} \parallel \vec{b}$ cùng phương $(\vec{b} \neq \vec{0}) \iff \exists k \in \mathbb{R}$:
$
\begin{cases}
a_1 = k b_1 \\
a_2 = k b_2 \\
a_3 = k b_3
\end{cases}
$

- f) $A(x_A, y_A, z_A), B(x_B, y_B, z_B)$:
  - $\vec{AB} = (x_B - x_A, y_B - y_A, z_B - z_A)$
  - Trung điểm của $AB$: $I \left( \frac{x_A + x_B}{2}, \frac{y_A + y_B}{2}, \frac{z_A + z_B}{2} \right) $ 

- g) Điểm chia đoạn thẳng theo tỷ cho trước.

  - Điểm $M$ chia đoạn $AB$ theo tỷ số $k \Rightarrow \overrightarrow{MA} = k \overrightarrow{MB}$.
    $
    \Rightarrow x_A - x_M = k (x_B - x_M) \Rightarrow x_A - k x_B = (1-k)x_M \Rightarrow x_M = \frac{x_A - kx_B}{1 - k}
    $
    $
    \begin{cases}
    x_M = \frac{x_A - kx_B}{1 - k}\\
    y_M = \frac{y_A - k y_B}{1 - k} , \, k \neq 1 \\
    z_M = \frac{z_A - k z_B}{1 - k}
    \end{cases}
    $

- h) Tọa độ trọng tâm $G$ của $\triangle ABC$
  $
  \begin{cases}
  x_G = \frac{x_A + x_B + x_C}{3} \\
  y_G = \frac{y_A + y_B + y_C}{3} \\
  z_G = \frac{z_A + z_B + z_C}{3}
  \end{cases}
  $