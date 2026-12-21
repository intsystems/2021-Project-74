import scipy.special as special
import numpy as np

class BanditNoiseLoopModel:

    @staticmethod
    def interest_init(M):
        assert M >= 0

        return np.random.uniform(-0.5, 0.5, size=M)

    @staticmethod
    def make_response_noise(interest, w, p):
        n = len(interest)

        assert n > 0
        assert w >= 0
        noise = np.random.binomial(1, p, size=n)
        noise_interest = np.where(noise, interest, -interest)
        if w > 0:  # As in scipy.stats.uniform(scale=0), consume no random draws at w=0.
            noise_interest = noise_interest + np.random.uniform(-w, w, size=n)
        return np.random.binomial(1, special.expit(noise_interest))

    @staticmethod
    def make_response(interest):
        n = len(interest)

        assert n > 0

        return np.random.binomial(1, special.expit(interest))


    @staticmethod
    def get_interest_update(l, M, actions, response, win_streak, lose_streak, b):
        assert M >= l > 0

        bias = np.random.uniform(0, 0.01, size=l)
        new_interest = np.zeros(M)
        # Only repetitions after the first response increase the reversal penalty.
        losses = np.maximum(lose_streak[actions] - 1, 0)
        wins = np.maximum(win_streak[actions] - 1, 0)
        new_interest[actions] = (response * bias * (1 + b * losses)
                                 - bias * (1 - response) * (1 + b * wins))
        return new_interest
