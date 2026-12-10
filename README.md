# Práctica 8 (Parte 1): XOR con ReLU y Tanh

La implementación y las salidas están en `entrega.ipynb`.

## Sobre las semillas

Los pesos iniciales se eligen al azar entre -1 y 1 (los sesgos arrancan en 0). `random.seed(n)` fija esa secuencia, así que con la misma semilla se obtiene siempre el mismo resultado. Con otra semilla la red arranca en otro punto, y por eso a veces aprende XOR y a veces no; a su vez variando los pesos en las inicializaciones cambian los resultados.

Entrenando 100 semillas (0 a 99) durante 2000 épocas:

| Activación oculta | Aprende XOR |
|---|---|
| ReLU | 25 de 100  |
| Tanh | 91 de 100  |

## 3. ¿Por qué la red con ReLU no aprende XOR correctamente?

La arquitectura **sí puede representar** XOR en **algunos casos** como con la semilla 1.
El problema es que **en la mayoría de las inicializaciones el descenso por gradiente no la encuentra**.

La causa principal es que ReLU devuelve 0 para toda entrada negativa, y ahí su gradiente también es 0. Si una neurona da 0 para las cuatro entradas, sus pesos no se actualizan más.

Es lo que pasa con la semilla 0: h2 nace con sus dos pesos negativos y nunca se activa.

**Pesos iniciales: ReLU, semilla 0**

| Neurona | w1      | w2      | b      |
|---------|--------:|--------:|-------:|
| h1      |  0.6888 |  0.5159 | 0.0000 |
| h2      | -0.1589 | -0.4822 | 0.0000 |
| salida  |  0.0225 | -0.1901 | 0.0000 |

Queda solo h1, que es positiva en las cuatro entradas y por lo tanto se comporta como una función lineal. XOR no es linealmente separable, así que lo mejor que puede hacer la red es responder 0.5 a todo, con una pérdida (MSE) de 0.25. La exactitud es del 50 %: clasifica todo como 0 y solo acierta (0,0) y (1,1).

En contraposición tenemos que la red aprende inicializada con la semilla 1. 

**Pesos iniciales: ReLU, semilla 1**

| Neurona | w1      | w2      | b      |
|---------|--------:|--------:|-------:|
| h1      | -0.7313 |   0.6949 | 0.0000 |
| h2      | 0.5275 |  -0.4899 | 0.0000 |
| salida  |  -0.0091 | -0.1010 | 0.0000 |

`h1` y `h2` nacen con un peso positivo y otro negativo, en orden inverso. Como las dos se activan con alguna entrada, ambas reciben gradiente y pueden ajustarse. En consecuencia la red logra aprender XOR.

## 6. ¿Por qué la red con Tanh sí aprende XOR?

Tanh es no lineal y su salida va de -1 a 1. Con las dos neuronas ocultas, las entradas son transformadas a un nuevo espacio en el que las dos clases sí pueden ser separadas por una recta, y esa separación es realizada por la neurona de salida, que es lineal.

A diferencia de ReLU, la derivada de Tanh (`1 - tanh²(z)`) no se anula para entradas negativas. Por eso los pesos pueden seguir siendo ajustados (siguen recibiendo señal para corregirse). Cuando la neurona se satura (salida cercana a -1 o 1), el gradiente se vuelve muy pequeño y el aprendizaje se hace más lento.

Es importante mencionar que no es infalible: en 9 de 100 inicializaciones no aprendió, porque el entrenamiento se estancó (por ejemplo, si la neurona se satura y su gradiente se vuelve casi 0).
