import random
import matplotlib.pyplot as plt
import math
import numpy as np
from scipy.integrate import quad

def getAllPrices(currentPrice, numIter, volatility, numSims):
    finalPrices = []

    for i in range(numSims):
        price = currentPrice
        for i in range(numIter):
            if random.random() < 0.5:
                price += volatility
            else:
                price -= volatility

        finalPrices.append(price)

    return finalPrices

def getMonteCarloPrice(finalPrices, strikePrice):
    sum = 0
    for price in finalPrices:
        sum += max(0, price - strikePrice)
    sum /= len(finalPrices)
    return sum

def pltMonteCarlo(finalPrices, ax):
    ax.hist(finalPrices, bins=range(min(finalPrices), max(finalPrices) + 2), edgecolor='black', align='left')
    ax.set_title('Histogram of Number Frequencies')
    ax.set_xlabel('Number')
    ax.set_ylabel('Frequency')

def handleAllMonteCarlo(currentPrice, strikePrice, numIter, volatility, numSims):
    finalPrices = getAllPrices(currentPrice, numIter, volatility, numSims)

    return getMonteCarloPrice(finalPrices, strikePrice)

def findAvg(list):
    sum = 0
    for num in list:
        sum += num
    return sum / len(list)

def findStd(list, avg):
    sum = 0
    for num in list:
        sum += abs(num-avg)
    return sum / len(list)

def bellCurve(x, mean, std_dev):
    """Probability Density Function of the Gaussian distribution."""
    return 1 / (math.sqrt(2 * math.pi * std_dev**2)) * np.exp(-((x - mean)**2) / (2 * std_dev**2))

def pltBinomial(currentPrice, standardDeviation, strike, volatility, numSims, ax):
    x = np.arange(currentPrice - 3 * standardDeviation, currentPrice + 3 * standardDeviation, 0.1)
    y = bellCurve(x, currentPrice, standardDeviation) * numSims * 2 * volatility

    ax.fill_between(x, y, where=(x >= strike), color='green', alpha=0.5, label='Above strike')

    ax.set_xlabel('Price')
    ax.set_ylabel('Probability Density')
    ax.set_title('Chances of Final Price')
    ax.legend()
    ax.plot(x, y)

def handleBinomial(currentPrice, strike, numIter, volatility):
    standardDeviation = math.sqrt(numIter) * volatility

    result, error = quad(lambda x: bellCurve(x, currentPrice, standardDeviation) * (x-strike), strike, currentPrice + 20 * standardDeviation)

    return result

def handleGraphs(currentPrice, strikePrice, numIter, volatility, numSims, doBinomial, doMonteCarlo):
    standardDeviation = math.sqrt(numIter) * volatility
    finalPrices = getAllPrices(currentPrice, numIter, volatility, numSims)

    fig, ax = plt.subplots()
    if doBinomial:
        pltBinomial(currentPrice, standardDeviation, strikePrice, volatility, numSims, ax)
    if doMonteCarlo:
        pltMonteCarlo(finalPrices, ax)

    return fig


print(handleBinomial(1000, 1100, 1000, 5))
print(handleAllMonteCarlo(1000, 1100, 1000, 5, 90000))
