# 프로젝트 기획

### 1. Baseline Refactoring

- DKT 모델의 경우 데이터를 불러오는 부분에서 각 feature를 선택할 수 있도록 하였다. 모델 앞단에서 선택된 feature 들만 indexing 하여 훈련하도록 수정하였다. 임베딩 레이어에서 각 feature 에 대한 임베딩이 아닌 누적 라벨인코딩을 통하여 하나의 임베딩 가중치를 공유하도록 하였다. 이는 feature 별로 각각 임베딩 하는 방법보다 소폭의 성능향상을 보였다.
    
    결과적으로 interaction, continuous, category columns 별로 데이터로더가 배치를 정하도록 하여 커스템 모델을 디자인할 때 편의성을 확보하였다.
    
- EDA preprocessing 코드를 작성하여 jupyter notebook 에서 각 팀원이 수행한 과정들을 모든 팀 전원이 한번에 실행 할 수 있도록 하였다. 라벨인코딩 과정을 포함하여 모델 학습 시 전처리 과정에서 시간을 절약할 수 있었다.

### 2.  EDA / feature engineering process

- 유저별 혹은 아이템별(문제, 시험, 풀이 시간) 특징을 이용해 새로운 파생변수를 제작하였다.
    
![유저의 평균 정답률 EDA 그래프](https://s3.us-west-2.amazonaws.com/secure.notion-static.com/d20165d0-4099-431c-8529-c004f9bf1e19/image_%282%29.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Content-Sha256=UNSIGNED-PAYLOAD&X-Amz-Credential=AKIAT73L2G45EIPT3X45%2F20230213%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20230213T043516Z&X-Amz-Expires=86400&X-Amz-Signature=d83cc86ba05ad8ad03bd68eb82c98e58254ee1b67fd1731395455a14e2ef6d22&X-Amz-SignedHeaders=host&response-content-disposition=filename%3D%22image%2520%282%29.png%22&x-id=GetObject)
    
    유저의 평균 정답률 EDA 그래프
    
    1. 유저별 / 문제별 / 시험지별 / 태그별 평균 정답률 (+ 일정 범위로 binning한 범주형 변수들)
    2. 문제를 풀었던 요일별 평균 정답률, 월별 평균 정답률
    3. 테스트별 문항 갯수
    4. 유저의 푼 문항 개수별 정답률
        
![유저의 푼 문항 개수별 정답률](https://s3.us-west-2.amazonaws.com/secure.notion-static.com/006519f5-1f27-4a49-9fc2-10a64f33c12c/image_%281%29.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Content-Sha256=UNSIGNED-PAYLOAD&X-Amz-Credential=AKIAT73L2G45EIPT3X45%2F20230213%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20230213T043338Z&X-Amz-Expires=86400&X-Amz-Signature=41473a7949d5b1fb2ba948bf6177885ffa2dbb682f488943ebcc96943570f373&X-Amz-SignedHeaders=host&response-content-disposition=filename%3D%22image%2520%281%29.png%22&x-id=GetObject)
       
유저의 푼 문항 개수별 정답률
        
    5. Elo 기법을 통한 문항별 / 태그별 / 시험별 난이도
    6. 문제 풀이에 걸린 시간 계산 (다음 문제 풀이 시작 시간 - 현재 문제 풀이 시작 시간)
    7. 부스팅 모델에 쓰일 시계열 정보를 담을 수 있는 변수 
       (현재까지 유저가 풀어온 문항의 누적 개수, 누적 정답률)
       (MA(Moving Average) : 이전 k개의 시점에서의 유저의 정답률)
        
- **Data Augmentation**
    
    Sequence Model에서는 각 유저별로 동일한 길이의 시퀀스 정보를 입력값으로 넣어줘야 한다. 이 때, 시퀀스가 긴 유저의 데이터를 제대로 활용할 수 없다는 문제가 있다. 이를 해결하기 위해 긴 유저의 데이터를 잘라서 새로운 유저로 만드는 data augmentation을 진행했다. 
    
    각 시험 별 마지막 문제를 기준으로 잘랐고, 결과적으로 유저 수를 시퀀스 길이 평균 32문항으로 7,442명에서 약 60,000명으로 증가시킬 수 있었다.  
    
- **Validation set을 새롭게 수립하는 전략 시도**
    
    프로젝트 초기 Validation set의 점수와 Leader board 상의 점수의 괴리가 컸고, 상관관계가 일정치 않아 여러 경우의 수를 두어 최적의 Validation set을 찾는 과정을 거쳤다.
    
    1. 가장 기본적인 방법으로, train data 내에서 유저의 시퀀스 길이를 고려하여 일정 비율을 valid data로 사용하는 전략 (8:2 or 7:3 split)
    2. train data와 test data에 담긴 모든 유저의 정보를 활용하여, 각 유저들이 마지막으로 푼 문제 정보들을 새로운 valid data로 사용하는 전략
    3. train data의 유저들이 마지막으로 푼 문제들을 valid data로 사용하는 전략 -- 이 방법은 시계열 형태를 다루지 않는 그래프 및 부스팅 모델에 한정하였다.


### 3. Modeling 

1. **시계열 모델**
- GRU
    - DKT task 에서 한 시점 이전의 정답 유무를 feature로 사용하여 기본적인 RNN based 모델을 제작하였다. Many-to-one 형태의 모델이며 핵심은 loss 를 가장 마지막 시계열에 대해서만 구하는 것이다.
        
      모든 시계열에 대한 정오답을 바탕으로 전체 loss에 대한 역전파를 보낼 수 있으나 마지막 문제에 대해서만 정오답을 파악하는 것이 목적이기 때문에 이 방법은 특정 AUC 이상의 성능이 보장되지 않았다. 
        
        ![GRU 모델 도식화](https://s3.us-west-2.amazonaws.com/secure.notion-static.com/91ba7632-527e-4f39-9968-58ae5808dfd7/GRU_%EA%B7%B8%EB%A6%BC.jpg?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Content-Sha256=UNSIGNED-PAYLOAD&X-Amz-Credential=AKIAT73L2G45EIPT3X45%2F20230213%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20230213T043905Z&X-Amz-Expires=86400&X-Amz-Signature=2db29768e1244c6a45c9fc1a0b458d01ce3e15401d3099ab81e6590edbb667e9&X-Amz-SignedHeaders=host&response-content-disposition=filename%3D%22GRU%2520%25EA%25B7%25B8%25EB%25A6%25BC.jpg%22&x-id=GetObject)
        GRU 모델 도식화

- LastQuery
    - Transformer 의 셀프어텐션 구조를 차용한 모델이다. Riiid 캐글 대회에서 SoTA를 달성한 모델로 셀프어텐션을 구하는 과정에서 Query 행렬과 Key 행렬의 내적을 마지막 Query 행벡터의 값으로만 구성한다.
        
        Transformer 기반의 모델은 Positional Encoding 과정이 필요하지만, 셀프 어텐션 이후 결과값들을 RNN 기반의 모델의 input 으로 넣어줌으로써 시계열 위치 정보 주입을 대체하였다.
        
        LastQuery 논문과의 차이점으로 전체 셀프어텐션 행렬 곱을 수행하되, 어텐션 점수 행렬에 마지막 Query 행벡터의 어텐션 점수를 크게 높이는 mask를 씌웠다. 이는 결과적으로 기존 논문 모델과 동일한 효과를 내었다.
        
         
        
        ![Last Query 모델 도식화](https://s3.us-west-2.amazonaws.com/secure.notion-static.com/7d397fac-4a10-4162-a78c-16fca0a5aea7/%EB%9D%BC%EC%8A%A4%ED%8A%B8_%EC%BF%BC%EB%A6%AC.jpg?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Content-Sha256=UNSIGNED-PAYLOAD&X-Amz-Credential=AKIAT73L2G45EIPT3X45%2F20230213%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20230213T043946Z&X-Amz-Expires=86400&X-Amz-Signature=b2085725aa759984819e6634f8fbb0a3d6ccf1a73f9c0863bacd6db1d16882cc&X-Amz-SignedHeaders=host&response-content-disposition=filename%3D%22%25EB%259D%25BC%25EC%258A%25A4%25ED%258A%25B8%2520%25EC%25BF%25BC%25EB%25A6%25AC.jpg%22&x-id=GetObject)
       Last Query 모델 도식화
        
- 두 모델의 성능 평가는 다음과 같으며, LastQuery 모델이 우위를 보였다.
    
    

![GRU, LastQuery 성능 비교](https://s3.us-west-2.amazonaws.com/secure.notion-static.com/63255d11-ec18-48fc-b531-af133e78e4cc/output.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Content-Sha256=UNSIGNED-PAYLOAD&X-Amz-Credential=AKIAT73L2G45EIPT3X45%2F20230213%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20230213T044429Z&X-Amz-Expires=86400&X-Amz-Signature=9962a3f3ad56795bcae8a02c0f1b83313dece3214804e356b709bbbba950f617&X-Amz-SignedHeaders=host&response-content-disposition=filename%3D%22output.png%22&x-id=GetObject)
        GRU, LastQuery 성능 비교

2. **그래프 모델**
- LightGCN
    - 추천시스템 분야 최초로 그래프 신경망을 사용한 NGCF 모델에서 경량화와 성능 향상을 달성한 모델로 torch.geometric 라이브러리를 활용하였다.
    - 그래프, 부스팅 모델의 validation 전략대로 validation set을 train set에서 분리하도록 수정하였다.
        
        validation set의 크기 (유저별 마지막 한 문제에서 세 문제) , 임베딩 layer 개수 (1-5), 임베딩 dimension 사이즈 (64, 128, 256) 등을 바꾸어 보며 성능을 테스트 했다.
        
        ![LightGCN 레이어별 성능 비교](https://s3.us-west-2.amazonaws.com/secure.notion-static.com/852b6d88-43ef-41b1-a310-b92468c7404b/output1.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Content-Sha256=UNSIGNED-PAYLOAD&X-Amz-Credential=AKIAT73L2G45EIPT3X45%2F20230213%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20230213T044511Z&X-Amz-Expires=86400&X-Amz-Signature=4e64f2cfeb9914fae81c8e5ef7977d4efa9ec77661eae9b61b5ba2cefe6a2cf3&X-Amz-SignedHeaders=host&response-content-disposition=filename%3D%22output1.png%22&x-id=GetObject)
        LightGCN 레이어별 성능 비교
        
        - Public 과 private 지표 들을 모두 고려했을 때, 임베딩 layer가 3일 때의 LightGCN 모델이 가장 성능이 높았다.


- UltraGCN
    - data-preprocessing에서 유저별 맞춘 문제 (Positive Interaction)와 틀린 문제 (Negative Interaction) 를 구분하여 따로 저장해 두었다.
        
        Positive interaction 들만을 interaction으로 간주하여 adjacency matrix를 생성하도록 하였다. Negative Sampling에서 negative interaction이 일어난 테스트 문제들을 우선적으로 뽑아오고 주어진 negative sampling 개수보다 적은 경우에만 random negative sampling을 진행하였다.
        
    - 기존 논문에서 사용한 top-k 유사도 들을 이용해 recall을 계산하는 방식에서, validation set 유저와 문제 정답여부들을 유사도 측정값들과 비교해 AUC를 계산하도록 수정하였다.

3. **부스팅 모델**
    
    부스팅 모델은 공통적으로 다음과 같은 특징을 가지고 있다.
    
    - 정형 데이터에 강하다.
    - 적은 데이터로도 좋은 성능을 낸다.
    - 학습 속도가 딥러닝 모델에 비해 비교적 빠르다.

- Catboost
    - Boosting model 중에서는 catboost 모델을 주로 활용하였다. 그 이유는 다음과 같다.
        - 범주형 feature에 강하다.
            - feature engineering을 통해 범주형 feature를 다수 생성했다.
        - 하이퍼 파라미터에 민감하지 않다.
    - 시계열 성질을 유지해보기 위해 has_time 파라미터를 활용하여 유저 별로 문제 풀이 순서가 유지될 수 있도록 사용해 보았다. AUC 지표에서 조금의 성능 향상이 있었지만, 여러 번 재현해봄으로서 의미 있는 성능 향상이 아니라고 판단하였다.
    - 특성의 중요도를 조절하기 위해 per_float_feature_quantization 파라미터를 활용하여 이전 문제의 정답 여부에서 파생된 변수들의 border count를 줄여서 넣어보았다. 수치형 변수들에 파라미터를 적용했을 때, 리더보드의 AUC 지표와 차이가 줄어 들었던 것을 확인하였다.
    - 유저의 시계열 정보를 활용할 수 있는 파생변수들을 넣었을 때, valid set에 대한 성능이 좋아지는 모습을 보였다. (유저의 누적 정답률, 누적 풀이 문항 수 등등)
    - 최종 스코어가 가장 높았던 모델의 경우 EDA feature는 문항과 시험지 ID를 모두 제거하는 대신 난이도, 정답률 등 특징을 적절히 설명할 만한 정보만을 활용했으며, 이전에 만들었던 파생변수 중 feature Importance가 높았던 몇 개의 변수들만 적용하였다.
        
        ![CatBoost 모델 AUC 스코어](https://s3.us-west-2.amazonaws.com/secure.notion-static.com/550717c6-32f6-4e6d-880f-c5c6d612f4af/%EC%BA%A3%EB%B6%80%EC%8A%A4%ED%8A%B8.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Content-Sha256=UNSIGNED-PAYLOAD&X-Amz-Credential=AKIAT73L2G45EIPT3X45%2F20230213%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20230213T044617Z&X-Amz-Expires=86400&X-Amz-Signature=71dfbae04306af3e03f664f06671c16ec7295e5da9f085f62018b1d76ac44203&X-Amz-SignedHeaders=host&response-content-disposition=filename%3D%22%25EC%25BA%25A3%25EB%25B6%2580%25EC%258A%25A4%25ED%258A%25B8.png%22&x-id=GetObject)
        
        CatBoost 모델 AUC 스코어
        
- LightGBM
    - Public score에서 catboost 모델은 로컬 valid set과 지표가 일치하지 않는 문제가 있었다. 이에 다른 부스팅 모델인 LightGBM 모델 역시 시도하였다.
    - 본 프로젝트에서는 범주형 feature를 많이 만들어 활용하였다. 그렇기에 수치형 feature에 상대적으로 강한 LightGBM에서 효과적인 지표를 기대할 수는 없었다.
    - Sweep을 활용하여 파라미터 튜닝을 하면서 진행하였고, 이 중 feature importance가 고른 편에 속하는 모델들이 과적합 등의 문제가 발생하지 않았다고 판단하고 이를 제출하였다.
        
        ![Lightgbm 튜닝 별 성능 비교](https://s3.us-west-2.amazonaws.com/secure.notion-static.com/02687161-18e3-4ee5-92dc-41b4b80ba9ae/lgbm.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Content-Sha256=UNSIGNED-PAYLOAD&X-Amz-Credential=AKIAT73L2G45EIPT3X45%2F20230213%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20230213T044634Z&X-Amz-Expires=86400&X-Amz-Signature=82d03c5072003948481449e084bb82b26bf573f3da5780bb376c1fb8ec86ca9b&X-Amz-SignedHeaders=host&response-content-disposition=filename%3D%22lgbm.png%22&x-id=GetObject)
        Lightgbm 튜닝 별 성능 비교
        
        수치형 feature를 많이 활용하지 않고, 튜닝을 적게 한 LightGBM은 리더보드에서 효과적인 지표를 보여주지 않았다. 정확도 또한 크게 떨어진 것을 확인할 수 있었다.
        
    - 이를 통해 public score와 로컬 valid score 사이의 간극은 catboost 모델만의 문제점이 아니라는 것을 확인하였다.