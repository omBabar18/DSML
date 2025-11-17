import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

# Load the dataset
data = pd.read_csv('../data/theft_patterns.csv')

# Assume the dataset has a 'items' column with lists of items
patterns = data['items'].apply(lambda x: x.split(','))

# Encode the patterns
te = TransactionEncoder()
te_ary = te.fit(patterns).transform(patterns)
df = pd.DataFrame(te_ary, columns=te.columns_)

# Apply Apriori algorithm
frequent_itemsets = apriori(df, min_support=0.5, use_colnames=True)

# Generate association rules
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

print("Frequent Itemsets:")
print(frequent_itemsets)

print("\nAssociation Rules:")
print(rules)

# Save the rules
rules.to_csv('loss_rules.csv', index=False)
