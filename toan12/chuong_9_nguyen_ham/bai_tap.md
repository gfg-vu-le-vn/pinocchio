# Nguyên hàm bài tập phần 1

## Bài tập

Xác định $a, b, c$ sao cho $g(x) = (a x^2 + b x + c) \sqrt{2x - 3}$
là một nguyên hàm của hàm số $f(x) = \frac{5x^2 - 3}{\sqrt{2x - 3}}$

A. 
$
\begin{cases}
a = 1 \\
b = 2 \\
c = -3
\end{cases}
$
B. 
$
\begin{cases}
a = 1 \\
b = -2 \\
c = 3
\end{cases}
$
C. 
$
\begin{cases}
a = 1 \\
b = -2 \\
c = -3
\end{cases}
$
D. 
$
\begin{cases}
a = 1 \\
b = 2 \\
c = 3
\end{cases}
$

---

## Bài tập

Cho $ \int f(x) \, dx = F(x) + C $. Khi đó với $a \neq 0$, $\int f(ax + b) dx$ bằng:

A. $ a F(ax + b) + C $
B. $ \frac{1}{a} F(ax + b) + C $
C. $ F(ax + b) + C $
D. $ \frac{1}{2a} F(ax + b) + C $

---

## Bảng nguyên hàm của các hàm số sơ cấp

| STT | Dạng nguyên hàm | Biểu thức |
|-----|-----------------|------------|
| 1   | $ \int dx $ | $ x + C $ |
|     | $ \int du $ | $ u + C $ |
| 2   | $ \int x^\alpha dx $ | $ \frac{x^{\alpha+1}}{\alpha+1} + C $ $(\alpha \neq -1)$ |
|     | $ \int u^\alpha du $ | $ \frac{u^{\alpha+1}}{\alpha+1} + C $ |

### Ví dụ

1) $ \int (x^3 + 2x^2 - 3x + 4) dx $
2) $ \int \sqrt{x} \, dx $
3) $ \int \frac{1}{x^2} dx $
4) Tính $f(u)$, biết $f'(x) = \frac{1}{\sqrt{x}}$ và $f(1) = 3$

A. $f(x) = 0$  
B. $f(x) = 6$  
C. $f(x) = 5$  
D. $f(x) = 4$

---

- $ \int u'u^\alpha \, du = \int u^\alpha \, dx = \frac{u^{\alpha + 1}}{\alpha + 1} + C, \alpha \neq -1 $

4) $ \int \cos{x} \sin^2{x} \, dx $  
HS sáng tác, dựa vào $ \int u'u^\alpha \, dx $

5) $ \int \frac{1}{x} \ln x \, dx $  
6) $ \int (1 + \tan^2 x) \tan^3 x \, dx $  
Để ý: $ \int (1 + \tan^2 x) \tan^3 x \, dx = \int (\tan^3 x + \tan^5 x) \, dx $
- Rút ra:  
$ \int (\tan^n x + \tan^{n+2} x) \, dx = \int (1 + \tan^2 x) \tan^n x \, dx = \frac{\tan^{n+1} x}{n+1} + C $

7) $ \int \frac{\sin^3 x}{\cos^5 x} \, dx = \int \frac{1}{\cos^2 x} (\tan^3 x) \, dx = \ldots $

---

## Bài tập

Hàm số nào sau đây là một nguyên hàm của hàm số $f(x) = \frac{2}{\sqrt{x+1}}$

A. $F(x) = 4\sqrt{x+1} $
B. $F(x) = 2\sqrt{x+1} $
C. $F(x) = \sqrt{x+1} $
D. $F(x) = \frac{1}{\sqrt{x+1}} $

**Đáp án:**  
Nhẩm đạo hàm $F'(x) \implies$ Chọn đáp án $\boxed{A}$

---

## Bài tập

Một nguyên hàm của hàm số $ f(x) = \sqrt[[3]](){3x+1} $ là

A. $ F(x) =\ \frac{1}{3} \sqrt[[3]](){3x+1} $
B. $ F(x) = \frac{1}{3} (3x+1) \sqrt[[3]](){3x+1} $
C. $ F(x) = \frac{1}{4} (3x+1) \sqrt[[3]](){3x+1} $
D. $ F(x) =\ \frac{1}{12} (3x+1) \sqrt[[3]](){3x+1} $

---

# Nguyên hàm bài tập phần 2

## Bài tập

Nguyên hàm $F(x)$ của hàm số $f(x) = x\sqrt{1+x^2}$ thỏa mãn điều kiện $F(\sqrt{3}) = 2$ là:

A. $F(x) = \frac{1}{3}(\sqrt{1+x^2})^3 - \frac{2}{3}$
B. $F(x) = \frac{2}{3}\sqrt{1+x^2} + \frac{2}{3}$
C. $F(x) = \frac{2}{3}(\sqrt{1+x^2})^3 - \frac{2}{3}$
D. $F(x) = \frac{2}{3}(\sqrt{1+x^2})^3 + \frac{8}{9}$

---

### Một số nguyên hàm thường gặp

3) 
- $ \int \frac{1}{x} \, dx = \ln |x| + C $
- $ \int \frac{1}{u} \, du = \ln |u| + C $
- $ \int \frac{u'}{u} \, dx = \int \frac{1}{u} \, du = \ln |u| + C $

a) $ \int \frac{1}{3x-2} \, dx $

- $ \int \frac{1}{ax+b} \, dx = \frac{1}{a} \ln |ax+b| + C $

b) $ \int \frac{4x-3}{x-2} \, dx $

c) $ \int \frac{x+2}{2x-1} \, dx = \int \frac{\frac{1}{2}(2x-1)+\frac{5}{2}}{2x-1} \, dx $

d) $ \int \frac{x^2 - 3x + 4}{x-1} \, dx $

---

## Bài tập

Tính $f(3)$, biết $f'(x) = \frac{x}{x^2+1}$ và $f(1) = \ln 2$

A. $f(3) = \ln 20 $
B. $f(3) = \frac{1}{2} \ln 20$
C. $f(3) = \frac{1}{2} \ln 5 $
D. $f(3) = \frac{1}{2} \ln 10$

---

f) $ \int \tan x \, dx $

g) $ \int \tan^3 x \, dx $; $ \int \tan^2 x \, dx $

h) $ \int \frac{1}{\sin x \cos x} \, dx = \int \frac{\frac{1}{\cos^2 x}}{\tan x} \, dx = \ln |\tan x| + C $

- $ \int \frac{1}{\sin 2x} \, dx $
- $ \int \frac{1}{\sin x} \, dx = \frac{1}{2} \int \frac{\frac{1}{\cos^2 \frac{x}{2}}}{ \tan \frac{x}{2}} dx = \ln \left| \tan \frac{x}{2} \right| + C $

i) $ \int \frac{1}{x \ln x} \, dx = \ln |\ln x| + C $

k) $ \int \frac{\cos x}{3\sin x - 4} \, dx $

e) $ \int \frac{2x+3}{x^2} \, dx $

---

4) $ \int e^x \, dx = e^x + C $, $ \int e^u \, du = e^u + C $
$ \int u' e^u \, dx = \int e^u \, du = e^u + C $

a) $ \int e^{3x+1} \, dx $
b) $ \int \cos x \, e^{\sin{x}} \, dx $
c) $ \int \frac{e^x}{1+e^x} \, dx $
d) $ \int \frac{1}{1+e^x} \, dx $ (thêm bớt)

---

5) $a > 0, a \neq 1:$
$ \int a^x \, dx = \frac{a^x}{\ln a} + C $, $ \int a^u \, du = \frac{a^u}{\ln a} + C $

Ví dụ:
$ \int (x^3 + 3^x) \, dx $

6) $ \int \cos x \, dx = \sin x + C $, $ \int \cos u \, du = \sin u + C $
- $ \int \sin x \, dx = -\cos x + C $, $ \int \sin u \, du = -\cos u + C $
- $ \int u' \cos u \, dx = \int \cos u \, du = \sin u + C $
- $ \int \cos ax \, dx = \frac{1}{a} \sin ax + C $
- $ \int u' \sin u \, dx = \int \sin u \, du = -\cos u + C $
- $ \int \sin ax \, dx = -\frac{1}{a} \cos ax + C $

---

# Nguyên hàm bài tập phần 3

## Bài tập

Tính:

a) $ \int (2\cos 3x + 3\sin 2x) \, dx $
b) $ \int \cos^2 x \, dx $
*Đáp án*
c) $ \int \sin^4 x \, dx $
*Đáp án*

---

d) $ \int \cos^3 x \, dx $
*Đáp án*

e) $ \int \cos^5 x \, dx $
*Đáp án*

---

## Bài tập

Tính: $ \int \cos 4x \sin 2x \, dx $

(để lại trên bảng cho bài sau!)

*Đáp án*

Làm thêm:
$ \int \cos x \sin 2x \cos 4x \, dx $
$ = \frac{1}{2} \int \cos \left(\sin 6x - \sin 2x\right) dx = \ldots $

---

## Bài tập

Tính:

a) $ \int \sin^4 x \cos^2 x \, dx $
*Đáp án*

b) $ \int \cos^3 x \sin^4 x \, dx $
*Đáp án*

---

7) $ \int \frac{1}{\cos^2 x} \, dx = \int (1 + \tan^2 x) \, dx = \tan x + C $
$ \int \frac{1}{\cos^2 u} \, du = \int (1 + \tan^2 u) \, du = \tan u + C $
$ \int \frac{1}{\sin^2 x} \, dx = \int (1 + \cot^2 x) \, dx = -\cot x + C $
$ \int \frac{1}{\sin^2 u} \, du = \int (1 + \cot^2 u) \, du = -\cot u + C $

**Ví dụ:**

1) $ \int \tan^2 x \, dx $
2) $ \int (2\tan^2 x + 3\tan x - 4) \, dx $
3) $ \int \tan^4 x \, dx $
4) $ \int \frac{1}{\sin^2 x \cos^2 x} \, dx $

$ = \int \frac{\sin^2 x + \cos^2 x}{\sin^2 x \cos^2 x} \, dx = \int \frac{1}{\cos^2 x} \, dx + \int \frac{1}{\sin^2 x} \, dx $

---

# Nguyên hàm bài tập phần 4

## Bài tập

$ \int \frac{1}{\cos^2 2x} \, dx $
*Đáp án*

## Bài tập

$ \int \frac{1}{1 + \sin 2x} \, dx $
*Đáp án*

Tương tự:
$ \int \frac{1}{1 - \sin 2x} \, dx $

---

## Tích phân của hàm số hữu tỉ bậc 2

### 1) Tích phân dạng $ \int \frac{ax + \beta}{ax^2 + bx + c} dx $
với $ax^2 + bx + c = 0$ có nghiệm kép $x_0$

- $ \int \frac{1}{ax^2 + bx + c} dx = \frac{1}{a} \int \frac{1}{(x - x_0)^2} dx = -\frac{1}{a(x - x_0)} + C $

**Nhớ:**
- $ \int \frac{1}{(x - \alpha)^2} dx = -\frac{1}{x - \alpha} + C $

**Ví dụ:**

a) $ \int \frac{1}{x^2 - 6x + 9} dx $
b) $ \int \frac{2x - 6}{x^2 - 6x + 9} dx $
c) $ \int \frac{2x + 1}{x^2 - 6x + 9} dx $
d) $ \int \frac{3x - 2}{x^2 - 6x + 9} dx $
e) $ \int \frac{2x^2 + 4x - 1}{x^2 - 6x + 9} dx $

Làm thêm: $ \int \frac{3x^2 - 4x + 2}{x^2 - 4x + 4} dx $

---

### 2. Tích phân dạng $ \int \frac{\alpha x + \beta}{ax^2 + bx + c} dx $ với $ax^2 + bx + c = 0$ có 2 nghiệm phân biệt

**Ví dụ:**
a) $ \int \frac{1}{x^2 - 4x + 3} \, dx $
*Đáp án*

b) $ \int \frac{1}{x^2 + x - 6} \, dx $
*Đáp án*

c) $ \int \frac{2x + 2}{x^2 + x - 6} \, dx $
*Đáp án*

d) $ \int \frac{2x^2 + 2x - 1}{x^2 - 5x + 4} \, dx $
*Đáp án*

Làm thêm:
$ \int \frac{3x^2 + 2x - 4}{x^2 - 7x + 12} \, dx $

---

# Nguyên hàm bài tập phần 5

## Quy tắc đồng nhất thức

- 
$
\frac{ax^3 + bx^2 + cx + d}{(x - \alpha)(x - \beta)(\gamma x^2 + \delta x + e)} = \frac{A}{x - \alpha} + \frac{B}{x - \beta} + \frac{Cx + D}{\gamma x^2 + \delta x + \varepsilon}
$

**Ví dụ:**

$ \int \frac{1}{(x - 1)(x - 2)(x - 3)} dx $
*Đáp án*

$ \int \frac{3x + 2}{x^2 - 5x + 6} dx $
*Đáp án*

Làm thêm!
$ \int \frac{5x + 1}{x^2 - 9x + 20} dx $

---

## 3. Tích phân dạng:
$ \int \frac{\alpha x + \beta}{ax^2 + bx + c} dx $ với $ax^2 + bx + c = 0$ vô nghiệm

**Ví dụ**

a) $ \int \frac{1}{1 + x^2} dx $
*Đáp án*

**Nhớ:**
- $ \int \frac{1}{1 + x^2} dx = \arctan x + C $
- $ \int \frac{1}{1 + u^2} du = \arctan u + C $
- $ \int \frac{u'}{1 + u^2} dx = \arctan u + C $

b) $ \int \frac{1}{x^2 + 4} dx $
*Đáp án*

c) $ \int \frac{1}{(x + 1)^2 + 9} dx $

d) $ \int \frac{1}{x^2 - 4x + 6} dx $

e) $ \int \frac{3x + 1}{x^2 + x + 1} dx $

---

$ \int \frac{x^2}{(x + 1)^{10}} dx $
*Đáp án*

Làm thêm:

$ \int \frac{(x + 2)^3}{(x - 1)^7} dx $

- Đặt $ t = x - 1 $

---

# Nguyên hàm bài tập phần 6

- Kỹ thuật đổi biến số

**Dạng:**  
$ \int u'u^\alpha dx = \int u^\alpha du = \frac{u^{\alpha + 1}}{\alpha + 1} + C, \alpha \neq -1 $

1) $ \int x(1 + x^2) \sqrt{1 + x^2} dx $

- Đặt $ u = 1 + x^2 $

Làm thêm

2) $ \int x(1 - x^2)^8 dx $
- Đặt $ u = 1 - x^2 $

---

- Cách nhìn để đổi biến số phức hợp:

$ \int u' f(u) dx = \int f(u) du $

Gặp $ \int x f(x^2) dx $, đặt $ t = x^2 $

$ \int \frac{x^3}{x^4 + 3x^2 + 2} dx $
*Đáp án*

Làm thêm:
$ \int \frac{x}{x^4 - 4x^2 + 3} dx$ Đặt $ t = x^2 $

---

Gặp $ \int x^{n-1} f(x^n) dx $, đặt $ t = x^n $

$ \int \frac{1}{x(x^3 + 1)} dx $
*Đáp án*

Làm thêm:

$ \int \frac{x^2}{1 + x^6} dx $

---

$ \int x^5 (1 - x^3)^8 dx $
*Đáp án*

Làm thêm: $ \int \frac{x^2 - 3}{x (x^4 + 3x^2 + 2)} dx $
*Đáp án*

---

- Gặp: $ \int \sin x \, f(\cos x) dx \quad \text{đặt } t = \cos x $
- $ \int \cos x \, f(\sin x) dx \quad \text{đặt } t = \sin x $

$ \int \frac{\sin^3 x}{\cos^2 x} dx $
*Đáp án*

# Nguyên hàm bài tập phần 7

## Nguyên hàm bài tập phần 7

$\int \frac{\sin 2x . \cos x}{1 + \cos x} \, dx \quad (2005B)$

Đáp án

Làm thêm
a) $\int \frac{\cos x + \sin x \cos x}{2 + \sin x} \, dx $
b) $\int \frac{\sin 2x}{4 - \cos^2 x} \, dx $
c) $\int \frac{\tan x}{\cos^3 x} \, dx $

page 35

$\int \frac{1}{\cos x} \, dx $

Đáp án

page 36

$\int \frac{\cos 3x}{\sin x} \, dx $

Đáp án

page 37

$\int \frac{\sin x + 2 \cos x}{\cos 2x} \, dx $

Đáp án

page 38

Gặp: $\int \frac{1}{\cos^2 x} f(\tan x) \, dx $, đặt $t = \tan x$

$\int \frac{1}{\cos^4 x} \, dx $

Đáp án

Tổng quát!
$\int \frac{1}{\cos^{2n} x} \, dx \quad \text{và} \quad \int \frac{1}{\sin^{2n} x} \, dx $

$\int \frac{1 + \sin x}{\cos^4 x} \, dx $

Đáp án:
- $I = \int \frac{1}{\cos^4 x} \, dx + \int \frac{\sin x}{\cos^4 x} \, dx $

page 39

---

# Nguyên hàm bài tập phần 8

## Nguyên hàm bài tập phần 8

$\int \frac{\sin^2 x}{\cos^4 x} \, dx $

Đáp án

page 40

$\int \frac{1}{\sin^2 x - 3\sin x \cos x - 4\cos^2 x} \, dx$

Đáp án

Tổng quát !
$\int \frac{1}{a\sin^2 x + b\sin x \cos x + c\cos^2 x} \, dx$
$= \int \frac{1}{\cos^2 x} \cdot \frac{1}{\left( a\tan^2 x + b\tan x + c \right)} \, dx \quad \text{đặt } t = \tan $

Làm thêm:
$\int \frac{1}{(\sin x + \cos x)^2} \, dx \quad \text{(SGK chuẩn)}$

page 41

$\int \frac{1}{\cos 2x} \, dx$

Đáp án

page 42

$\int \frac{\tan^4 x}{\cos 2x} \, dx$

Đáp án

page 43

$\int \frac{1}{\sin x \cos^3 x} \, dx$

Đáp án

page 44

---

# Nguyên hàm bài tập phần 9

## Nguyên hàm bài tập phần 9

Gặp: $\int \frac{1}{x} f(\ln x) \, dx \text{ đặt } t = \ln x.$

$\int \frac{\ln x}{x(2 + \ln x)} \, dx$

Đáp án

Làm thêm: $\int \frac{\ln^2 x}{x(1 + \ln x)} \, dx$

page 45

$\int_1^e \frac{x^2 + 2 \ln x}{x} \, dx$

Đáp án

page 46

Gặp: $\int f(e^x) \, dx \quad$ đặt $\, t = e^x$

$\int \frac{1}{e^x + 2 e^{-x} + 3} \, dx \quad (2006.B)$

Đáp án

Làm thêm:
$\int \frac{1}{e^x + 1} \, dx \quad (2009.D)$

Đáp án

$\int \frac{e^{3x}+1}{e^x + 1} \, dx \quad (SGK chuẩn)$

Đáp án

page 47

$\int \frac{1}{e^x - 1} \, dx $

Đáp án

page 48

$\int \frac{e^{2x}}{e^x + 1} \, dx $

Đáp án

page 49

---

# Nguyên hàm bài tập phần 10

## Nguyên hàm bài tập phần 10

$\int \frac{1}{e^{2x} - 4e^x + 3} \, dx $

Đáp án

page 50

$\int \frac{2^x - 1}{e^x} \, dx \quad (SGK chuẩn) $

Đáp án

page 51

$\int \frac{\cos x}{1 + \cos x} \, dx $

Đáp án

page 52

$\int \frac{\cos x - \sin x}{\sin x + \cos x} \, dx $

Đáp án

page 53

$\int \frac{\cos x}{\sin x + \cos x} \, dx = I $

Đáp án

page 54

---

# Nguyên hàm bài tập phần 11

## Nguyên hàm bài tập phần 11

$\int \frac{\sin x}{2 \cos x + 3 \sin x} \, dx $

Đáp án

page 55

$\int \frac{3 \sin x - 5 \cos x}{2 \sin x + 3 \cos x} \, dx = K $

Đáp án

page 56

$\int \frac{x^2 + e^x + 2x^2 e^x}{1 + 2e^x} \, dx \quad (2010.A) $

Đáp án

page 57

• Tích phân của hàm số vô tỉ đơn giản (chỉ chứa một căn thức)

$\int \frac{1}{1 + \sqrt{2 + x}} \, dx $

Đáp án

Làm thêm:
$\int \frac{x}{1 + \sqrt{x - 1}} \, dx \quad (2009.A) $

page 58

$\int \frac{4x - 1}{2 + \sqrt{2x + 1}} \, dx \quad (2011.D) $

Đáp án

Làm thêm.
a) $\int x^3 \sqrt{1 + x^2} \, dx $
b) $\int \frac{1}{x \sqrt{x^2 + 4}} \, dx \quad (2003.A) $
c) $\int x \sqrt{2 - x^2} \, dx \quad (2013.B) $

page 59

---

# Nguyên hàm bài tập phần 12

## Nguyên hàm bài tập phần 12

$\int 3x \sqrt{7 - 3x^2} \, dx $

Đáp án

page 60

$\int \frac{e^{2x}}{\sqrt{1 + e^x}} \, dx $

Đáp án

page 61

$\int \frac{\ln x \sqrt{1 + 3 \ln x}}{x} \, dx \quad (2004.B) $

Đáp án

page 62

$\int \frac{\sin 2x + \sin x}{\sqrt{1 + 3 \cos x}} \, dx \quad (2005.A) $

Đáp án

page 63

•
Vì $ \left( \frac{ax + b}{cx + d} \right)' = \frac{ad - bc}{(cx + d)^2} $.
Gặp: $ \int \frac{(ax + b)^n}{(cx + d)^{n+2}} \, dx $ thì đặt $ t = \frac{ax + b}{cx + d} $

$\int \frac{(2x - 1)^3}{(3x + 2)^5} \, dx $

Đáp án

Làm thêm:
$\int \frac{(3x - 1)^5}{(4x + 3)^7} \, dx $

page 64

# Nguyên hàm bài tập phần 13

## Kỹ thuật thêm bớt

### Bài tập 1

Tính các nguyên hàm sau:

- $ \int \frac{x}{(x+1)^3} \, dx $
  - Đáp án

- $ \int \frac{x}{(x+1)^2} \, dx $
  - Đáp án

---

#### Trang 65

- $ \int \frac{1}{x(x^4 + 1)} \, dx$
  - Đáp án

#### Trang 66

- $ \int \frac{1}{x^2(1+x)} \, dx $
  - Đáp án

Làm thêm:

- $ \int \frac{1}{x(1+x)^2} \, dx $
- $ \int \frac{1}{x(1+x^2)} \, dx $

---

#### Trang 67

### Bài tập

Tính $ I = \int \frac{1 - x^2}{x + x^3} \, dx $

A. $ I = \ln \left| \frac{x}{1 + x^2} \right| + C \quad$
  
B. $ I = \ln \left| \frac{1 + x^2}{x} \right| + C $

C. $ I = 3 \ln \left| \frac{x}{1 + x^2} \right| + C \quad$

D. $ I = \ln \left| \frac{1 + x^2}{3x} \right| + C $

- Đáp án

---

#### Trang 68

- $ \int \frac{1}{\sqrt{x+1} + \sqrt{x-1}} \, dx $

  - Đáp án

Làm thêm:

- $ \int \frac{1}{\sqrt{x+1} + \sqrt{x}} \, dx \quad (\text{SGK chuẩn}) $

---

#### Trang 69

---

# Nguyên hàm bài tập phần 14

### Bài tập

Tính $ I = \int \frac{x}{3x - \sqrt{9x^2 - 1}} \, dx $

A. $ I = \frac{1}{27} \left( 9x^2 + 1 \right)^{\frac{3}{2}} + x^3 + C $

B. $ I = \frac{1}{27} \left( 9x^2 - 1 \right)^{\frac{3}{2}} + \frac{x^3}{3} + C $

C. $ I = \frac{1}{27} \left( 9x^2 - 1 \right)^{\frac{3}{2}} + x^3 + C $

D. $ I = \frac{1}{54} \left( 9x^2 - 1 \right)^{\frac{3}{2}} + x^3 + C $

- Đáp án

---

#### Trang 70

- $ \int \frac{\cos x - \sin x}{1 + \sin 2x} \, dx $
  - Đáp án

---

#### Trang 71

- $ \int \frac{\cos 2x}{(\sin x + \cos x + 2)^2} \, dx $
  - Đáp án

---

#### Trang 72

- $ \int \left( \frac{\sin x - \cos x}{\sin x + \cos x} \right)^2 \, dx $
  - Đáp án

Làm thêm:

- $ \int \left( \frac{\sin x - \cos x}{\sin x + \cos x} \right)^3 \, dx $

---

#### Trang 73

- $ \int \frac{\ln(e x)}{3 + x \ln x} \, dx $ (HVQHQT.96)
  - Đáp án

- $ \int \frac{(1+x)e^x}{1 + x e^x} \, dx $ \quad (SGK chuẩn)
  - Đáp án

---

#### Trang 74

---

# Nguyên hàm bài tập phần 15

## Phương pháp nguyên hàm từng phần

- Cho $ u $ và $ v $ là hai hàm có đạo hàm. Lúc đó:
  - $ d(uv) = u \, dv + v \, du $
  - $ \Rightarrow \int d(uv) = \int u \, dv + \int v \, du $
  - $ \Rightarrow \int u \, dv = uv - \int v \, du $

**Nhất log nhì đa tam mũ tứ lượng!**
(Xem trang sau)

---

### $ \int \ln x \, dx $

- Đáp án

Làm thêm:

a) $ \int \ln (1 + x) \, dx $

b) $ \int x^2 \ln x \, dx $

---

#### Trang 75

**⚠️ Cách đặt $ u $ và $dv$ trong tích phân từng phần**
- $ \int f(x) g(x) \, dx $ với $f(x), g(x)$ là hai hàm trong bốn hàm: logarit (log), đa thức (đa), lượng giác (lượng), mũ (mũ), phải dùng phương pháp tích phân từng phần.

---

#### Trang 76

- $ \int \ln^2 x \, dx $
  - Đáp án

Làm thêm:

- $ \int \ln^3 x \, dx $

Rút ra: Gặp $ \int p(x) . f(\ln x) \, dx $:

Đặt:
$
\begin{cases}
u = f(\ln x) \\
dv = p(x) \, dx
\end{cases}
$

---

#### Trang 77

- $ \int x^3 \ln^2 x \, dx $
  - Đáp án

Làm thêm:

a) $ \int \frac{\ln x}{x^3} \, dx$

b) $ \int x \ln(1 + x) \, dx $ \quad (SGK chuẩn)

---

#### Trang 78

- $ \int \left(x^3 + \frac{1}{x}\right) \ln^2 x \, dx $
  - Đáp án

**Chú ý:** Gặp $ \int \frac{1}{x} f(\ln x) \, dx $ thì đổi biến số đặt $t = \ln x$

- $ \int \left(\frac{x^2 + 1}{x}\right)(\ln^2 x + 3 \ln x) \, dx\ $
  - Đáp án

Làm thêm:

- $ \int \left( 2x - \frac{3}{x} \right) \ln x \, dx$ (2010.D)

---

#### Trang 79

---

# Nguyên hàm bài tập phần 16

- $ \int \frac{1 + \ln(x+1)}{x^2} \, dx \quad \text{(2012.4)} $
  - Đáp án

---

#### Trang 80

- $ \int \frac{x^2 - 1}{x^2} \ln x \, dx $ (2013.A)
  - Đáp án

Làm thêm:

- $ \int \frac{3 + \ln x}{(x+1)^2} \, dx $ (2009.B)
  - Đáp án

---

#### Trang 81

- $ \int \ln(x^2 - x) \, dx \quad \text{(2004.D)} $
  - Đáp án

---

#### Trang 82

- $ \int \frac{\ln(\sin x)}{\cos^2 x} \, dx $
  - Đáp án

---

#### Trang 83

- $ \int \cos x \ln(1 + \cos x) \, dx $
  - Đáp án

---

#### Trang 84

---

# Nguyên hàm bài tập phần 17

- $ \int x \sin x \, dx $
  - Đáp án

#### Trang 85

Gặp: $ \int P(x) . f(\sin x, \cos x) \, dx $

Đặt 
$
\begin{cases}
u = P(x) \\
dv = f(\sin x, \cos x) \, dx
\end{cases}
$

- $ \int x (1 + \sin 2x) \, dx \quad \text{(2012.D)}\quad (\text{SGK chuẩn}) $
  - Đáp án

Làm thêm:

- $ \int (x + 1) \sin 2x \, dx $ (2014.D)

---

#### Trang 86

- $ \int x \sin^2 x \, dx $
  - Đáp án

Làm thêm:

- $ \int x \cos^3 x \, dx $
  - Đáp án

---

#### Trang 87

**Chú ý:** 
Gặp $ \int x^n f(\sin x, \cos x) \, dx $ phải áp dụng tích phân từng phần $ n $ lần

- $ \int (x^2 - 2x)(\sin x + 2\cos x) \, dx $
  - Đáp án

---

#### Trang 88

- $ \int \sin \sqrt{x} \, dx$
  - Đáp án

Làm thêm:

- $ \int \sin(\sqrt[[3]](){x}) \, dx$
- $ \int (3x + 1) \sin \sqrt{x} \, dx$

---

#### Trang 89

---

# Nguyên hàm bài tập phần 18

- $ \int x \sin \sqrt{x} \, dx $
  - Đáp án

---

#### Trang 90

- $ \int x \tan^2{x} \, dx $
  - Đáp án

---

#### Trang 91

- $ \int \frac{x \sin{x}}{\cos^3{x}} \, dx $
  - Đáp án

---

#### Trang 92

- $ \int \frac{x + \sin{x}}{\cos^2{x}} \, dx $
  - Đáp án

---

#### Trang 93

Gặp: $ \int P(x) f(e^x) \, dx $

Đặt 
$
\begin{cases}
u = P(x) \\
dv = f(e^x) \, dx
\end{cases}
$

- $ \int (x - 2) e^{2x} \, dx $ (2006.D)
  - Đáp án

- $ \int (x^2 + 2x - 1) e^{2x} \, dx \quad \text{(SGK chuẩn)}$
  - Đáp án

---

#### Trang 94

---

# Nguyên hàm bài tập phần 19

- $ \int \frac{x.e^x}{(1 + e^x)^2} \, dx $
  - Đáp án

---

#### Trang 95

- $ \int e^{\sqrt{x}} \, dx $
  - Đáp án

Làm thêm:

- $ \int (2x - 1) e^{\sqrt{x}} \, dx $

---

#### Trang 96

- $ \int e^{2x} \sin{3x} \, dx $
  - Đáp án

Làm thêm:

- $ \int e^{2x} \sin^2{x} \, dx = \int e^{2x} \cdot \frac{(1 - \cos2x)}{2} \, dx $

---

#### Trang 97

- $ \int e^{\sin{x}} \sin{2x} \, dx $
  - Đáp án

---

#### Trang 98

- $ \int e^{\sin^2{x}} \sin{x} \cos^3{x} \, dx $
  - Đáp án

---

#### Trang 99

---

# Nguyên hàm bài tập phần 20

- $ \int \cos(\ln{x}) \, dx $
  - Đáp án

Làm thêm:

- $ \int \cos^2(\ln{x}) \, dx $
  - Đáp án

---

#### Trang 100

- $ \int (\tan^2{x} + \tan{x} + 1) e^x \, dx $
  - Đáp án

---

#### Trang 101

- $ \int \left( \frac{1}{\ln{x}} - \frac{1}{\ln^2{x}} \right) dx $
  - Đáp án

---

#### Trang 102

### Bài tập

Tìm hàm số $ f(x) $ biết rằng $ f'(x) = ax + \frac{b}{x^2} $, $ f'(1) = 0 $, $ f(-1) = 4 $, $ f(1) = 2 $

A. $ f(x) = \frac{x^2}{2} + \frac{1}{x} + \frac{5}{2} \quad $

B. $ f(x) = \frac{x^2}{2} - \frac{1}{x} + \frac{5}{2} $

C. $ f(x) = -\frac{x^2}{2} - \frac{1}{x} + \frac{7}{2} \quad $

D. $ f(x) = \frac{x^2}{2} - \frac{1}{x} - \frac{5}{2} $

- Đáp án

---

#### Trang 103

### Bài tập

Biết $ \int f(u) \, du = F(u) + C. $ $ \int f(3x + 1) \, dx $ bằng:

A. $ F(3x + 1) + C \quad $

B. $ 3F(3x + 1) + C $

C. $ \frac{1}{3} F(3x + 1) + C \quad $

D. $ 3F(x) + 1 + C $

- Đáp án

---

#### Trang 104

### Bài tập

Cho $ \int f(u) \, du = 2x^2 + x + C. $ Tính $ \int f(x^2) \, dx$

A. $ 2x^2 + x + C \quad $

B. $ 2x^4 + x^2 + C $

C. $ \frac{4x^3}{3} + x + C \quad $

D. $ \frac{x^3}{3} + x + C $

- Đáp án

---

#### Trang 105

### Bài tập

Biết $ \int f(x) \, dx = \frac{x - 2}{x + 1} + C $. Tính $ \int f(e^x) \, dx $.

A. $ 3(x + \ln(1 + e^x) + \frac{1}{1 + e^x}) + C \quad $

B. $ 3(x - \ln(1 + e^x) - \frac{1}{1 + e^x}) + C $

C. $ 3(x - \ln(1 + e^x) + \frac{1}{1 + e^x}) + C \quad $

D. $ x - \ln(1 + e^x) + \frac{1}{1 + e^x} + C $

- Đáp án

---

#### Trang 106

- $ \int \frac{x^{2013}}{(1 + x^2)^{1008}} $ (KTRA NH.2013)
  - Đáp án

---

#### Trang 107

- $ \int \frac{\ln x - 1}{x^2 - \ln^2 x} \, dx $
  - Đáp án

---

#### Trang 108