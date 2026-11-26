import pandas as pd
import numpy as np
from sklearn.naive_bayes import MultinomialNB


counts = pd.read_excel("Доп/13 задание 1.xlsx", header=0)
n_spam = int(counts.iloc[0, 1])
n_ham  = int(counts.iloc[0, 2])


words_raw = pd.read_excel("Доп/13 задание 2.xlsx", header=0)
words_raw.iloc[:, 0] = words_raw.iloc[:, 0].astype(str).str.strip()
words_df = words_raw.set_index(words_raw.columns[0])
words_df.columns = [str(c).strip() for c in words_df.columns]
words_df = words_df.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

assert "спам" in words_df.columns and "не спам" in words_df.columns, words_df.columns.tolist()
spam_col, ham_col = "спам", "не спам"


text = "Access Cash Remove Refund Million Investment Bonus".split()


vocab = [str(w).strip() for w in words_df.index]
for w in text:
    w = str(w).strip()
    if w not in vocab:
        vocab.append(w)


X_train = pd.DataFrame(
    [
        [int(words_df.loc[w, spam_col]) if w in words_df.index else 0 for w in vocab],
        [int(words_df.loc[w, ham_col])  if w in words_df.index else 0 for w in vocab],
    ],
    columns=vocab,
)

X_train.columns = X_train.columns.astype(str)

y_train = np.array([0, 1])            # 0 = спам, 1 = не спам
priors = [n_spam / (n_spam + n_ham), n_ham / (n_spam + n_ham)]


model = MultinomialNB(alpha=1.0, fit_prior=False, class_prior=priors)
model.fit(X_train, y_train)


x_test = pd.DataFrame([[text.count(w) for w in vocab]], columns=vocab)
x_test.columns = x_test.columns.astype(str)

proba = model.predict_proba(x_test)[0]
classes = list(model.classes_)
p_spam = proba[classes.index(0)]
p_ham  = proba[classes.index(1)]

log_lik_spam = x_test.values[0] @ model.feature_log_prob_[classes.index(0)]
log_lik_ham  = x_test.values[0] @ model.feature_log_prob_[classes.index(1)]

F_spam, F_ham = np.exp(log_lik_spam), np.exp(log_lik_ham)



print('F("спам"): ', F_spam)
print('F("не спам")', F_ham)
print('P(спам | письмо)', p_spam)
print("Класс письма:", "спам" if p_spam > p_ham else "не спам")