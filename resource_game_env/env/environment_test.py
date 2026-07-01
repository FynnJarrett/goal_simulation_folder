from resource_game import ResourceGame

from pettingzoo.test import parallel_api_test

if __name__ == '__main__':
    env = ResourceGame(10,10,100,1000)
    parallel_api_test(env, num_cycles=1000)


