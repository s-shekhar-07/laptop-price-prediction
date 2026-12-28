from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.config import FOLDS, SEED, SIGNATURE, TEST_SIZE


def families(df):
    return df[SIGNATURE].astype(str).agg("|".join, axis=1)


def train_test(df):
    groups = families(df)
    train, test = next(GroupShuffleSplit(1, test_size=TEST_SIZE, random_state=SEED).split(df, groups=groups))
    return df.iloc[train], df.iloc[test]


def folds():
    return GroupKFold(FOLDS, shuffle=True, random_state=SEED)
