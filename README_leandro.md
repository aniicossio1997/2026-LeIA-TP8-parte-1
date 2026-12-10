# LeIA 2026 · Práctica 8 (Parte 1) · XOR con redes neuronales

La implementación de las redes (ejercicios 1, 2, 4 y 5) está en `entrega.ipynb`.
Aquí se encuentran las respuestas a las preguntas 3 y 6.

## Ejercicio 3: por qué la red con ReLU falla

**La red con ReLU falla casi siempre porque sus neuronas pueden "morirse": se apagan y dejan de aprender.**

ReLU funciona como un interruptor. Si el valor que le llega a la neurona es negativo, devuelve 0 y la neurona queda apagada. Si es positivo, lo deja pasar tal cual.

El problema es cómo se entrena. Para corregir un peso, el entrenamiento reparte el error hacia atrás por la red (backpropagation) multiplicando varios factores, y uno de ellos es la derivada de ReLU, que vale 0 cuando la neurona está apagada. Como es una multiplicación, si ese factor es 0 el resultado es 0, por lo tanto el peso no recibe ninguna señal de error y no se corrige. Si la neurona está apagada en las cuatro entradas del XOR, nunca se va a corregir y queda "muerta" durante todo el entrenamiento.

Nuestra red tiene solo 2 neuronas ocultas, así que no hay margen para que una muera. En ese caso queda una sola neurona útil, que solo puede trazar una recta para separar los casos, y para XOR hace falta combinar al menos dos. XOR no es linealmente separable: no hay ninguna recta que deje los 1 de un lado y los 0 del otro.

Esto es justo lo que pasa con la semilla 0. La neurona H2 arranca apagada en las cuatro entradas, no se corrige nunca, y la red termina respondiendo siempre 0.5 (MSE = 0.25), con los 9 gradientes en 0.

Igual, esta red sí permite representar XOR. Con la semilla 1 cada neurona se activa en alguna entrada, entonces las dos reciben señal de error y la red aprende (MSE ≈ 1e-30). O sea, que funcione o no depende de los pesos con los que arranca. En el barrido de 50 semillas, ReLU aprendió XOR solo en 13.

## Ejercicio 6: por qué la red con Tanh aprende

**La red con Tanh aprende XOR porque tiene una capa oculta no lineal y sus neuronas nunca se apagan del todo.**

Como ninguna recta separa los casos del XOR, hace falta una capa oculta con una activación no lineal. Las dos neuronas tanh transforman las entradas a un espacio donde las clases sí quedan separables con una recta, y la neurona de salida hace ese corte.

Tanh no es un interruptor sino una curva suave. Su derivada siempre es mayor que 0, aunque a veces sea muy chica. Eso significa que las neuronas ocultas siempre reciben algo de señal de error, no se mueren y siguen corrigiéndose durante todo el entrenamiento.

Con las semillas 0 y 1 la red aprendió XOR (MSE ≈ 1e-24 y 1e-29), y en el barrido de 50 semillas lo logró en 45. No es infalible (falló en 5), pero es mucho más confiable que ReLU.

## Comparación

| | ReLU | Tanh |
|---|---|---|
| Derivada | 0 si el valor es negativo | siempre mayor que 0 |
| Riesgo | la neurona se apaga y el entrenamiento se congela | casi ninguno |
| Semilla 0 | no aprende (MSE 0.25) | aprende |
| Semilla 1 | aprende | aprende |
| Barrido de 50 semillas | 13/50 | 45/50 |
