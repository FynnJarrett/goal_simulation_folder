Model training:

env: players have a goal list and resources. Each round, a player assigns resources to goals or to attacking/defending. Players earn score by goal_value * resources_spent and can gain resources from conflict with other players

Model: BlockMLP encoder -> Transformer model. Fails to cooperate on aligned equilibria in Kerrusian games with T = 0.7 after 2000 iters.

run model training using training_sweep

EGTA:

egta_game: Simplified form of env game to represent the decisions in abstract meant to represent group conflict. Players can spend on their highest E goal, their shared T goal, or their shared Es goal 

run with egta_sweep