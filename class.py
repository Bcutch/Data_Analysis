from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

import pandas as pd
import numpy as np

def split(data):

    train_data, test_data, train_class, test_class = train_test_split(
        data.drop(columns=['Class']), data['Class'], test_size=0.2, random_state=42, stratify=data['Class'], shuffle=True     
    )

    return train_data, test_data, train_class, test_class

def LDA(data):

    train_data, test_data, train_class, test_class = split(data)

    lda = LinearDiscriminantAnalysis()
    lda.fit(train_data, train_class)

    class_prediction = lda.predict(test_data)

    print(confusion_matrix(test_class, class_prediction))

def SVM(data):

    train_data, test_data, train_class, test_class = split(data)

    svm = SVC(kernel='linear', random_state=42)
    svm.fit(train_data, train_class)

    class_prediction = svm.predict(test_data)

    print(confusion_matrix(test_class, class_prediction))

    