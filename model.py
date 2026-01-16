import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder

import warnings
warnings.filterwarnings('ignore')


def wrangle_data():
    # Read Data
    data = pd.read_csv('data/KaggleV2-May-2016.csv')
    # Data Cleaning
    cols = ['ScheduledDay', 'AppointmentDay']
    for col in cols:
        data[col] = pd.to_datetime(data[col]).dt.normalize() # Type cast Date time data types

    # Feature Engineering
    data['waiting_days'] = (data['AppointmentDay'] - data['ScheduledDay']).dt.days
    data['Appointmentday'] = data['AppointmentDay'].dt.day_of_week
    data['IsWeekend'] = data['Appointmentday'].isin([5,6]).astype(int)

    # FIlter Errornous Date i.e waiting days in negative values
    errornous_date = data[data['waiting_days']<0]
    data = data[~data.index.isin(errornous_date.index)]

    features = [
        'Age',
        'Gender',
        'Scholarship',
        'Hipertension',
        'Diabetes',
        'Alcoholism',
        'Handcap',
        'SMS_received',
        'waiting_days',
        'Appointmentday',
        'IsWeekend'
    ]

    X = data[features]
    y = data['No-show']

    # Encode Categorical Columns
    encoder = LabelEncoder()
    X['Gender'] = encoder.fit_transform(X['Gender'])
    y = y.map({'No':0, 'Yes':1})

    return X, y

def train_model(X, y):
    Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.3, random_state=42)

    model = RandomForestClassifier(random_state=42, class_weight='balanced')
    model.fit(Xtrain, ytrain)
    return model, Xtest, ytest

def evaluate_model(model, Xtest, ytest):
    ypred = model.predict(Xtest)
    report = classification_report(ytest, ypred)
    return report

if __name__ == '__main__':
    X, y = wrangle_data()
    model, Xtest, ytest = train_model(X,y)
    report = evaluate_model(model, Xtest, ytest)
    print(report)