# Generative Model Part 1

패턴 인식에서 분류에 쓰이는 모델은 크게 2가지이다. Generative model(생성 모델)과 discriminative model(판별 모델)이다. generative 모델은 sample data set을 생성하는 모델이다. 다시 말해서 학습하는 데이터의 분포를 학습하게 된다. 반면에 판별 모델은 샘플을 생성하지 못한다. 

* 생성 모델의 가장 큰 예 : Gan

## What does it mean to learn a **generative model**?

## Learning a Generative Model
* Suppose we are given images of dogs
* We want to learn a probability distribution p(x) such that
    * Generation: If we sample X_new ~ p(x), X_new should look like a dog(sampling)
    Implicit model (단순한 generation)
    강아지와 같은 이미지를 만들어 낼 수 있음
    * Density estimation: p(x) should be high if x looks like a god, and low otherwise(anomaly detection)
    Also known as **explicit** models. (입력이 주어졌을때 확률 값을 얻어 낼 수 있는 모델)
    어떤 이미지가 들어왔을 때 확률값이 어떤 이미지 같은지 분류하는 것
    * Unsupervised representation learning: We should be able to learn what these images have in common, e.g., ears, tail, etc(feature learning)
    공통 특징 추출
    * Then how can we represent p(x)?

## Basic Discrete Distributions 0,1,2 같이 정해진 값이 final set 인 경우

* Bernoulli distribution (0, 1) 동전의 앞 뒤 처럼
* Categorical distribution 주사위

## Example 
* Modeling RGB == 256 * 256 * 256
* Binary pixel image == 2^n

Structure Through Independence
What if X1, …, Xn are independent, then

p(x1, …, xn) = p(x1)p(x2)⋯p(xn)
How many possible states? 2^n-1 

How many parameters to specify p(x1, ... xn) ? n

--> 말도 안됨

## Conditional Idependence
* Three Important rules
    * Chain rule: 파라미터들이 독립적이던 않던 상관 없음 어떠한 가정 없음
    p(x1, …, xn) = p(x1)p(x2 |x1)p(x3 |x1, x2)⋯p(xn |x1, ⋯, xn−1)
    * Bayes' rule:
    p(x| y) = p(x, y)/p(y) = p(y|x)p(x)/p(y)
    * Conditional independence: 가정 z 가 주어졌을때에 x,y는 독립적이다.
    If x ⊥ y |z then p(x|y,z) = p(x|z)
    
    위의 Chain rule에서는 아무것도 달라진게 없으니 파라미터 숫자는 변하지 않음 2^n-1

    * Now, suppose Xi+1 ⊥ X1, …, Xi−1 |X (Markov assumption),then (뒤에 픽셀은 앞에만 independent 한다고 할 때)
    p(x1, …, xn) = p(x1)p(x2 | x1)p(x3 |x2)⋯p(xn |xn−1)
    * How many parameters? 2n - 1 앞에 식으로 계산하면 이렇게 나옴

    * Hence, by leveraging the Markov assumption, we get exponential reduction on the number of parameters.
    * Auto-regressive models leverage this Conditional Independence.


## Auto-regressive Model
![image1](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%202.24.44%20PM.png)
chain rule을 이용한 모델, variable 순서에 따라 값이 또 달라짐.

## NADE: Neural Autoregressive Density Estimator
![image2](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%202.25.19%20PM.png)
![mage3](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%202.25.24%20PM.png)

## Pixel RNN
![image4](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%202.25.30%20PM.png)
![image5](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%202.28.59%20PM.png)

# Generative Models Part 2 (Pratical)

# Latent Variable Models

## Variational Autoencoder(reconstructing inputs)

* Variational inference(VI)
    * The goal of VI is to optimize the **variational distribution** that best matches the **posterior distribution**.
    * Posterior distribution: pθ(z|x) (z==latent vector, observation이 주어졌을 때 내가 관심있어하는 random variable의 확률분포)
    * Variational distribution: qϕ(z|x) (Posterior distribution을 찾는데에 목적이 있음, 위에가 얻기 힘들기 때문에 최적화 할 수 있는 값으로 근사한 것)
* In particular, we want to find the variational distribution that minimizes the KL divergence between the true posterior.

## Variational Auto-encoder

복잡한 데이터 생성 모델을 설계하고 대규모 set에 적응 할 수 있게 해줌
input data를 잠재변수 z로 encoding 한 후, 스스로 input을 복원해 내는 방법

![image](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%202.54.52%20PM.png)

* Posterior distribution을 근사하는 Variational distribution을 찾는다.

![image2](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%202.55.47%20PM.png)

* 궁극적으로는  VD, PD 사이의 KL variable을 줄이는게 목적인데 불가능하니 ELBO를 키워서 얻어내는 방법(같은 효과를 냄)
![image3](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%202.55.53%20PM.png)
* Reconstruction Term: 인코더를 통해서 입력을 보냈다가 다시 돌아오는 auto-encoder loss 를 줄이는 것
* Prior Fitting Term: 잔뜩 있는 이미지들의 분포가 prior distribution의 분포와 비슷하게 만들어 주는 것
* 따라서 Implicit한 Generative 모델이라고 할 수 있음 

![image4](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%202.55.59%20PM.png)

* Explicit 한 모델 아님, 확률 모름

![image5](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%202.56.06%20PM.png)
* 이미지를 이렇게 만들어 냄

## Adversarial Auto-encoder
![image6](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%202.56.14%20PM.png)
가우시안을 안쓰고 싶을 때에 gan을 사용해서 latent distribution 사이의 분포를 맞춰 줌. 
장점 : 샘플링만 가능해도 이걸 맞출 수 있다. 성능도 VAE보단 좋음

## GAN(Generative Adversarial Network)
Generator과 Discriminator가 서로 대립하여 서로의 성능을 점차 개선해 나가는 개념
i.e. Two player game, 도둑이 위조지폐를 만들고 싶은데 그걸 잘 분별하는 경찰이 존재 그걸 바탕으로 도둑은 경찰을 속임 이것의 반복 --> 궁극적으로 generator의 성능을 높이는 것 --> implicit model

![image7](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.04.04%20PM.png)

## GAN vs. VAE
* GAN
enerator model의 목적 자체가 어떤 data의 분포를 학습하는 것이 아님
진짜 같은 sample을 generate하는 것이 목적

* VAE
data의 분포를 학습하고 싶은데, 이 data가 다루기 힘들기 때문에 variational inference(변화 추론)하는 방법
VAE는 data 분포가 잘 학습되기만 하면 sampling (=data generation)이 저절로 따라옴

![i13](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.04.09%20PM.png)

## GAN Objective
제너레이터가 픽스가 되어있을 때에 얘를 갈라주는rp optimal discriminator.
![i12](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.04.15%20PM.png)

![i11](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.04.26%20PM.png)
설명 모르겠다..

## DCGAN
GAN을 이미지 도메인으로 한 것, 안에 여러가지 좋은 테크닉들이 있다. 
![i10](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.04.57%20PM.png)

## Info-GAN
학습을 할 때에 z를 통해 이미지만 만드는게 아니라 클래스를 써서 특정 modal에 집중할 수 있도록
![i9](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.05.02%20PM.png)

## Text2Image
문장이 주어지면 이미지를 만들어 내는 것, 네트워크가 엄청 복잡함
![i8](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.05.09%20PM.png)

## Puzzle-GAN
이미지 안에 sub patch들이 들어가면 원래 이미지를 통해서 복원 하는 것
![i7](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.05.14%20PM.png)

## CycleGAN
GAN를 활용해서 이미지 사이의 도메인을 바꾸는 것, 굉장히 중요하다. (i.e. 말 --> 얼룩말)
![i6](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.05.19%20PM.png)
![i5](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.05.26%20PM.png)

## Star-GAN
한국에서 나온 논문인데 이미지를 인풋에 따라서 원하는 이미지로 바꾸게 하는 것(controlling image)
![i4](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.05.33%20PM.png)

## Progressive-GAN
저차원부터 고해상도로 점차 학습해나가는 것
![i3](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.05.38%20PM.png)

## Progressive-GAN
![i12](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.05.44%20PM.png)

## and WAY MORE
gan 논문이 엄청 많다, 빨리 발전하는 중
![i1](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/main/notes/wiki/Screen%20Shot%202021-08-13%20at%203.05.50%20PM.png)