Game: players have goals and resources, each round is scored by adding up goal_value * resources_spent, and players can also attack each other to gain or lose resources

Models are BlockMLP to Transformer, trained to optimise for maximum score. They fail to cooperate on aligned outcomes in Kerrusian games.



Run through train -> plot_game
