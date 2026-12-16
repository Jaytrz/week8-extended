Jayden Trzpuc

2.2

NN MAE RESULTS
-------------------------
Neural Network MAE: 6.47

The final layer doesn't have an activation function because the network is predicting a numerical value instead of choosing between categories. In my previous classification projects, I used softmax because it converts the outputs into probabilities. Here, I need the network to predict order volume, so it needs to be able to output any numerical value instead of being limited to probabilities between 0 and 1.

3.1

LN RESULTS
-------------------------
Larger Network MAE: 6.45

My larger network had an MAE of 6.45, compared to 6.47 with the smaller network. The larger network performed slightly better, but the difference was very small. I think this happened because the smaller network was already learning the patterns in the data, so adding more neurons did not make much of a difference.

3.2

Day-Only RESULTS
-------------------------
Day-Only Network MAE: 14.87

My day-only neural network had an MAE of 14.87, compared to 14.58 for my Part 1 linear regression. The results were very close, but the linear regression performed slightly better. I noticed that removing the weekday features made the neural network much less accurate. This shows that knowing the weekday helped the model make better predictions.

4.1 (Table is in blackboard)

The neural network technically performed the best, with an MAE of 6.45 compared to 6.59 for weekday regression. I don't think the difference is big enough to say the neural network was significantly better. The difference is only 0.14, which is very small, especially when the noise floor is around 6.4.

The small neural network also had an MAE of 6.47, which was almost identical to the larger network. This tells me that adding more layers and neurons did not really improve the predictions. The neural network won by a small amount, but the simpler regression model achieved nearly the same result without needing as much complexity. If I were choosing a model for this problem, I would have a hard time justifying the extra complexity of a neural network for such a small improvement.

4.2

Looking at my results, the features I gave the model mattered much more than the type of model I chose. My small neural network with the weekday features had an MAE of 6.47. When I removed those features and only gave it the day number, the MAE increased to 14.87. That is a pretty steep drop in performance.

The same thing occurred with linear regression. The MAE of linear regression was 14.58 when it just had the day number as input. After including the weekday information, the MAE of linear regression became 6.59.

Both models were able to make good predictions when they have the correct information. The pattern of weekdays was important as the order volume is different according to the day of the week. The models could not recognize the weekly pattern without having the weekday information.

In a real project, I would invest much time to understand the data and select meaningful features before working on building a more complex model. I prefer to provide good information to a simple model rather than providing poor information to a complex model. If the data is simple and has clear trends and patterns, I would start with a simple model and check the performance of it.

4.3

The model that I would use in case of complex data and patterns is a neural network. In the forecasting assignment, the data is quite simple. There is an upward trend and a weekly pattern. Therefore, a simple regression model will be able to learn the patterns if the appropriate features are provided.

It turned out that neural networks are not always superior to other models just because of their complexity. In addition, the type of the problem plays a crucial role in the choice of the model. Thus, for images and other complex patterns, I would prefer a neural network. In case of simple data with obvious patterns, I would prefer a simple model at first and then assess its performance.