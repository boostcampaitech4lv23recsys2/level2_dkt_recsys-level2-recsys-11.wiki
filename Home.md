네이버 부스트캠프 AI Tech 4기 11조의 dkt대회 프로젝트 깃헙입니다.  
[랩업 리포트](https://github.com/boostcampaitech4lv23recsys2/level2_dkt_recsys-level2-recsys-11/wiki/Wrap-up-report)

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