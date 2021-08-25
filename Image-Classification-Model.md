# Model

## Model with PyTorch

### Overview
#### 이제, 데이터 셋으로 원하는 출력을 만들어 줄 모델을 구성할 차례입니다.

![image1](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.42.58%20PM.png)

### Model
#### What is a model?
- In general, a model is an informative representation of an object, person or system.

![image2](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.43.06%20PM.png)
- 모델이란, 시스템의 모형을 디자인하는 것. 인풋을 넣었을 때에 원하는 형태의 아웃풋(카테고리 클래스)가 나오게 하는 시스템.

## Design Model with PyTorch

### PyTorch
#### Open Source Machine Learning Framework
- 장점 : 자유롭고 ,파이토닉하고 연구, 공부하기 좋은 프레임 워크이다. 파이 토닉하기 때문에 유연하고 다이나믹함, 제한이 많이 없음. 구성요소들을 이해하기 쉬움.

#### Low-level, Pythonic, Flexibility
![img3](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.43.44%20PM.png)
![img4](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.43.49%20PM.png)
- 왼쪽의 케라스와 달리 간결하지 않고 모든 과정을 로우레벨로 이해해야 함.
- 대신 자유롭게 정교하게 각각의 개체들 및 로직을 추가, 수정할 수 있음.
- 코드를 이해하는 것만으로도 트레이닝이 어떻게 이루어지는지 이해할 수 있음.

### nn.Modules
#### Pytorch 모델의 모든 레이어는 nn.Module 클래스를 따른다.

![img6](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.44.02%20PM.png)

- 저장소 같은 개념으로 init에 모듈을 사용해서 모델들을 정의한다.
- 모델을 구성할 수 있는 모듈 모든 컨볼루션, 리니어 등 모든 레이어는 nn 모듈을 상속 받고 따름.

### modules
#### __init__에서 정의한 또 다른 nn.Modules
![img7](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.44.18%20PM.png)
- 정의한 모델과 그에 연결된 여러 레이어 모듈들을 저장해놓은 것을 볼 수 있으며 모델을 저장하고 불러올 수 있다.
- 사용하는 모듈을 미리 정의하고 저장소로서 가지고 있는 것이라고 생각하면 되고 modules을 사용해서 정의된 것을 바탕으로 forward()를 수행한다.

### forward(순전파)
- 이 모델(모듈)이 호출 되었을 때 실행 되는 함수
    - 딥러닝의 전파 방향대로 구현하는 것 
![img8](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.44.24%20PM.png)
- 모듈을 상속할 때에 필요한 함수
- 모델이 가진 연결점을 순방향으로 전파시키는 것
- 모델이 학습데이터를 입력받아서 forward propagation을 진행시키는 함수

### nn.Module Family
#### nn.Module을 상속받은 모든 클래스의 공통된 특징
![img9](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.44.31%20PM.png)
- 모든 nn.Module은 child modules를 가질 수 있다.
    - 내 모델을 정의하는 순간, 그 모델에 연결된 모든 module을 확인할 수 있다.
    - 파라미터를 저장하는 modules의 특징으로 역전파를 할 때에도 모듈에 있는 것을 사용해서 파라미터를 간편하게 업데이트 함. 

- 모든 nn.Module은 forward() 함수를 가진다.
    - 내가 정의한 모델의 forward()를 한번만 실행한 것으로 그 모델의 정의된 모듈 각각의 forward()가 실행된다.
    - 모듈을 정의 함으로 인해 모든 포워드를 연결하고 실행할 수 있다. --> 재사용 쉬움

### Parameters
#### 모델에 정의되어 있는 modules가 가지고 있는 계산에 쓰일 Parameter
- 하단의 각각의 함수로 모듈이 가진 파라미터들을 확인할 수 있음
![img10](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.44.39%20PM.png)

#### 각 모델 파라미터 들은 data, grad, requires_grad 변수 등을 가지고 있습니다.
- Parameter는 텐서를 베이스로 가지는 클래스라고 할 수 있다.
    - data
    - grad: 각각의 파라미터가 순전파를 거치며 로스가 가질 수 있는 미분값을 저장하는 것
    - requires_grad: bool type, false일 때는 gradient update를 하지 않음, 학습이 되지 않게 만들 수 있음
![img11](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.44.44%20PM.png)

### Pytorch의 Pythonic
#### Pythonic하다는 것의 장점

- Python의 Dictionary

![img12](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.44.50%20PM.png)
- 우리가 형식과 구조를 미리 알고 있다면 여러가지 응용이 가능할 뿐더러, 발생할 수 있는 에러들도 핸들링 할 수 있다!
- 형식이 자유롭다. 의미만 이해하면 다른 모델들을 연결, 업데이트 시키는 것이 쉽다. 

## Pretrained Model
- 모델을 직접 설계하는 것 보다도 미리 만들어진 모델을 활용하는 것이 실용적일 수 있다.
### Computer Vision의 발전
#### Computer Vision의 발전으로 현재 상당히 많은 일을 자동화 할 수 있습니다.
![i1](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/ffa32580d2d2f251173f55cb858e6c6b57e0d0da/notes/wiki/Screen%20Shot%202021-08-25%20at%202.32.24%20PM.png)
### ImageNet
#### 획기적인 알고리즘 개발과, 검증을 위해 높은 품질의 데이터 셋은 필수적입니다.
- ImageNet이 CV역사의 발전을 크게 도왔다. 대용량의 이미지로 만들어진 모델들을 검증할 수 있게 되었다.  

![i2](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/ffa32580d2d2f251173f55cb858e6c6b57e0d0da/notes/wiki/Screen%20Shot%202021-08-25%20at%202.32.32%20PM.png)
### Computer Vision의 발전
#### ImageNet이 만들어 지고 나서...
- 일반화된 데이터셋을 만들 수 있었고 그걸로 모델들이 계속 발전할 수 있었음.

![i3](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/ffa32580d2d2f251173f55cb858e6c6b57e0d0da/notes/wiki/Screen%20Shot%202021-08-25%20at%202.32.39%20PM.png)
### Pretrained Model의 배경
#### 모델 일반화를 위해 매번 수 많은 이미지를 학습시키는 것은 까다롭고 비효율적.
![ㅑ4](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/b6255894af9f5fd14a6a1c0a1c49d5a50959ffbc/notes/wiki/Screen%20Shot%202021-08-25%20at%202.53.44%20PM.png)

내 목적에 맞게 다듬어서 사용
### 이미 공개되어 있는 수 많은 Pretrained Model
#### 미리 학습된 좋은 성능이 검증되어 있는 모델을 사용하면 시간적으로 매우 효율적
![i5](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/ffa32580d2d2f251173f55cb858e6c6b57e0d0da/notes/wiki/Screen%20Shot%202021-08-25%20at%202.32.53%20PM.png)
### torchvision.models
#### 너무나도 손쉽게 모델 구조와 Pretrained Weight를 다운로드 할 수 있습니다.
![i6](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/ffa32580d2d2f251173f55cb858e6c6b57e0d0da/notes/wiki/Screen%20Shot%202021-08-25%20at%202.33.01%20PM.png)
## Transfer Learning
- pretrained 된 모델을 우리 문제로 가져와서 바라 보는 것(빌려 쓰는 것)
### CNN base 모델 구조 (simple)
#### Input + CNN Backbone + Classifier → Output
![i7](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/ffa32580d2d2f251173f55cb858e6c6b57e0d0da/notes/wiki/Screen%20Shot%202021-08-25%20at%202.33.07%20PM.png)
### Code Check
#### Torchvision model 구조
![i](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/ffa32580d2d2f251173f55cb858e6c6b57e0d0da/notes/wiki/Screen%20Shot%202021-08-25%20at%202.33.15%20PM.png)
#### fc == fully connected layer == classifier
### 내 데이터, 모델과의 유사성
#### Ex) ImageNet Pretraining
![i](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/ffa32580d2d2f251173f55cb858e6c6b57e0d0da/notes/wiki/Screen%20Shot%202021-08-25%20at%202.33.24%20PM.png)
#### 실생활에 존재하는 이미지를 1000개의 다른 Class로 구분하자
Ex) 강아지, 고양이, 사과, 휴대폰, 의자, 화분, 안경, 컵, etc.
### 내 데이터, 모델과의 유사성
#### 내가 설정한 문제와 비교
![i](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/ffa32580d2d2f251173f55cb858e6c6b57e0d0da/notes/wiki/Screen%20Shot%202021-08-25%20at%202.33.32%20PM.png)
#### Pretraining 할 때 설정했던 문제와 현재 문제와의 유사성을 고려
### Case by Case
#### Case 1. 문제를 해결하기 위한 학습 데이터가 충분하다.
![i](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/ffa32580d2d2f251173f55cb858e6c6b57e0d0da/notes/wiki/Screen%20Shot%202021-08-25%20at%202.33.37%20PM.png)
- CNN backbone: 이미지들의 피쳐 추출
- Classifier: 추출된 피쳐 임배딩을 바탕으로 새로 클래스 정의하는 것
- 데이터가 충분하고 유사도가 높으면 CNN backbone의 training은 굳이 안함. --> feature extraction
- 데이터가 충분하고 유사도가 높으면 둘 다 training --> fintuning
#### Case 2. 학습 데이터가 충분하지 않은 경우..
![i](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/ffa32580d2d2f251173f55cb858e6c6b57e0d0da/notes/wiki/Screen%20Shot%202021-08-25%20at%202.33.43%20PM.png)
- 데이터가 충분하지 않더라도 유사도가 높으면 이미 트레인 된 모델로 classifier를 구현할 수 있다.
- 데이터가 충분하지 않고 유사도가 낮으면 아무것도 못함.