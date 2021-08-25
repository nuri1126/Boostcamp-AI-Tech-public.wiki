# Model with PyTorch

## Overview
#### 이제, 데이터 셋으로 원하는 출력을 만들어 줄 모델을 구성할 차례입니다.

![image1](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.42.58%20PM.png)
- 이미지를 인풋으로 아웃풋으로 원하는 expression이 되는 근간

### Model
#### What is a model?
- In general, a model is an informative representation of an object, person or system.

![image2](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.43.06%20PM.png)
- 모델이란, 시스템의 모형을 디자인하는 것. 인풋을 넣었을 때에 원하는 형태의 카테고리 클래스가 나오게 하는 시스템.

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

- 저장소 같은 개념으로 init에 모델들을 정의한다.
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
- 모델이 가진 연결점을 순방향으로 전파시키는 것
- 모듈을 상속할 때에 필요한 함수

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
    - requires_grad: bool type, false일 때는 그라디언트 업데이트를 하지 않음, 학습이 되지 않게 만들 수 있음
![img11](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.44.44%20PM.png)

### Pytorch의 Pythonic
#### Pythonic하다는 것의 장점

- Python의 Dictionary
![img12](https://github.com/nuri1126/Boostcamp-AI-Tech-public/blob/0442236c7464d3f465f4c520c8bcdc00e6c4ff65/notes/wiki/Screen%20Shot%202021-08-25%20at%2012.44.50%20PM.png)
- 우리가 형식과 구조를 미리 알고 있다면 여러가지 응용이 가능할 뿐더러, 발생할 수 있는 에러들도 핸들링 할 수 있다!
- 형식이 자유롭다. 의미만 이해하면 다른 모델들을 연결, 업데이트 시키는 것이 쉽다. 
