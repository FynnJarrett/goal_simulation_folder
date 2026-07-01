class neural_network(nn.Module):
    def __init__(self, state_dim, *args: np.Any, **kwargs: np.Any) -> None:
        super().__init__(*args, **kwargs)
        self.nn.flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Linear(128,16)
        )
    
    def forward(self, state):

        state = self.nn.flatten()
        logits = self.linear_relu_stack(state)

        return logits