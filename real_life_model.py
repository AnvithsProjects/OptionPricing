# CKNS89LS03W6Q0G7
from statistics import variance

import numpy as np
import yfinance as yf
import datetime
import random
import math
from scipy.integrate import quad
from scipy.stats import norm

from matplotlib import pyplot as plt

class ComplexModel():
    def __init__(self, tickerSymbol):
        self.tickerSymbol = tickerSymbol
        self.stock = yf.Ticker(tickerSymbol)
        self.data = self.stock.history(start="2023-01-01", end="2024-10-01")

        self.data.index = self.data.index.map(lambda x: str(x)[:10])

        bond_data = yf.Ticker("^TYX")
        historical_data = bond_data.history(start="2023-01-01", end="2023-12-31")

        assert len(self.data) != 0

        print(self.data)


    def averagePriceChange(self):
        sum = 0
        for i in range(len(self.data)-1):
            currPrice = self.data.iloc[i, 0]
            nextPrice = self.data.iloc[i+1, 0]
            percentChange = abs((nextPrice - currPrice)/currPrice)

            day1 = self.data.index[i]
            day2 = self.data.index[i+1]
            start = datetime.date(int(day1[0:4]), int(day1[5:7]), int(day1[8:10]))
            end = datetime.date(int(day2[0:4]), int(day2[5:7]), int(day2[8:10]))
            days_between = (end - start).days
            percentChange /= days_between

            sum += percentChange
        return sum/len(self.data)

    def annualVolatility(self):
        average = 0
        dailyReturns = []
        for i in range(len(self.data)-1):
            currPrice = self.data.iloc[i, 0]
            nextPrice = self.data.iloc[i+1, 0]

            day1 = self.data.index[i]
            day2 = self.data.index[i + 1]
            start = datetime.date(int(day1[0:4]), int(day1[5:7]), int(day1[8:10]))
            end = datetime.date(int(day2[0:4]), int(day2[5:7]), int(day2[8:10]))
            days_between = (end - start).days

            dailyReturn = math.log(nextPrice/currPrice) / days_between
            dailyReturns.append(dailyReturn)
            average += dailyReturn
        average /= len(self.data)

        variance = 0
        for i in range(len(dailyReturns)):
            variance += (dailyReturns[i] - average) ** 2
        variance /= len(dailyReturns)

        variance = math.sqrt(variance) * math.sqrt(252)
        return variance

    def getRiskFreeIntrestRate(self, date):
        data = yf.download("^IRX", start=date, end="2024-10-01", progress=False, interval="1d")

        assert not data.empty

        return data.iloc[0,0]

    def getNumIter(self, startDate, endDate):
        return (datetime.date(int(endDate[0:4]), int(endDate[5:7]), int(endDate[8:10])) - datetime.date(int(startDate[0:4]), int(startDate[5:7]), int(startDate[8:10]))).days

    def getStartPrice(self, startDate):
        return self.data.loc[startDate].iloc[0]

    def getAllPrices(self, currentPrice, numSims, volatility, numIter):
        finalPrices = []

        for i in range(numSims):
            price = currentPrice
            for i in range(numIter):
                if random.random() < 0.5:
                    price *= (volatility+1)
                else:
                    price /= (1+volatility)

            finalPrices.append(price)

        return finalPrices

    def getMonteCarloPrice(self, finalPrices, strikePrice):
        sum = 0
        for price in finalPrices:
            sum += max(0, price - strikePrice)
        sum /= len(finalPrices)
        return sum

    def handleAllMonteCarlo(self, startDate, endDate, numSims, strikePrice):
        volatility = self.averagePriceChange()
        numIter = self.getNumIter(startDate, endDate)
        startPrice = self.getStartPrice(startDate)
        finalPrices = self.getAllPrices(startPrice, numSims, volatility, numIter)
        return self.getMonteCarloPrice(finalPrices, strikePrice)

    def blackScholes(self, startDate, endDate, strikePrice):
        startPrice = self.getStartPrice(startDate)
        time = self.getNumIter(startDate, endDate)/365
        baseRate = self.getRiskFreeIntrestRate(startDate)
        volatility = self.annualVolatility()

        d1 = (math.log(startPrice/strikePrice) + ((baseRate/100) + volatility**2/2)*time)/(volatility*math.sqrt(time))
        d2 = d1 - volatility*math.sqrt(time)

        return norm.cdf(d1)*startPrice - norm.cdf(d2)*strikePrice*math.exp(-baseRate*time/100)

    def binomialResult(self, startDate, endDate, strikePrice):
        volatility = self.averagePriceChange()
        numIter = self.getNumIter(startDate, endDate)
        startPrice = self.getStartPrice(startDate)
        normalizer, waste = quad(lambda x: self.rawBellCurve(x, startPrice, volatility, numIter), 0,100000)
        result, error = quad(lambda x: self.rawBellCurve(x, startPrice, volatility, numIter) * (x-strikePrice), strikePrice, 100000)
        return result / normalizer

    def handleRealGraphs(self, startDate, endDate, numSims, strikePrice):
        volatility = self.averagePriceChange()
        numIter = self.getNumIter(startDate, endDate)
        startPrice = self.getStartPrice(startDate)
        finalPrices = self.getAllPrices(startPrice, numSims, volatility, numIter)
        allPrices = list(map(int, finalPrices))

        ma = max(allPrices)+2
        mi = min(allPrices)-2

        fig, ax = plt.subplots()
        self.monteCarloGraph(allPrices, ax)
        self.binomialGraph(startPrice, volatility, numIter, numSims, ma, mi, strikePrice, self.highestOccuring(finalPrices), ax)
        return fig

    def binomialGraph(self, currPrice, volatility, numIter, numSims, ma, mi, strike, highestFreq, ax):
        x = np.arange(mi, ma, 0.01)

        totalRaw, error = quad(lambda x: self.rawBellCurve(x, currPrice, volatility, numIter), 0,100000)

        multiplier = highestFreq / self.rawBellCurve(currPrice, currPrice, volatility, numIter)

        y = self.rawBellCurve(x, currPrice, volatility, numIter) * multiplier * 1.1
        ax.fill_between(x, y, where=(x >= strike), color='green', alpha=0.5, label='Above strike')
        ax.set_xlabel('Price')
        ax.set_ylabel('Probability Density')
        ax.set_title('Chances of Final Price')
        ax.legend()
        ax.plot(x, y)

    def highestOccuring(self, list):
        timesPerItem = {}
        maxVal = 0
        for elem in list:
            if elem in timesPerItem.keys():
                timesPerItem[elem] += 1
            else:
                timesPerItem[elem] = 1

        for val in timesPerItem.values():
            if val > maxVal:
                maxVal = val

        return maxVal

    def monteCarloGraph(self, intPrices, ax):
        ax.hist(intPrices, bins=range(min(intPrices), max(intPrices) + 2), edgecolor='black', align='left')
        ax.set_title('Histogram of Number Frequencies')
        ax.set_xlabel('Number')
        ax.set_ylabel('Frequency')

    def rawBellCurve(self, x, mean, volatility, numIter):
        netIncreases = np.log(x/mean) / np.log(1+volatility)
        standardDeviation = math.sqrt(numIter)

        return np.exp(-netIncreases**2/(2*standardDeviation**2))


