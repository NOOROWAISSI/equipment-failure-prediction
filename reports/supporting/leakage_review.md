# Data leakage review

- The training CSV was split into 48,000 training rows and 12,000 validation rows. The two sets shared zero row indices.
- The class column was excluded from the model inputs. Each target label matched its original row in both sets.
- The preprocessing unit test confirmed that a missing validation value was filled with the training median (3). Test result: 1 passed.
