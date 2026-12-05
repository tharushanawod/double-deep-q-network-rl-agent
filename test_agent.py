from q_learning_agent import ModifiedQLearningAgent

agent = ModifiedQLearningAgent(seed=42)

agent.start_episode()

agent.learn(
    (),
    ("NEW_ROUTE", 1),
    0.0
)

agent.learn(
    ((1,),),
    ("ADD", 2),
    0.000003
)

agent.learn(
    ((1, 2),),
    ("ADD", 3),
    0.000005
)

agent.learn(
    ((1, 2, 3),),
    ("ADD", 6),
    0.000007
)

for key, value in agent.q_table.items():

    state, action = key

    print(
        "State:", state,
        "Action:", action,
        "Q:", value
    )