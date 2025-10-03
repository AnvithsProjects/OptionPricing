import datetime

import streamlit as st
import matplotlib as plt
from streamlit import text_input

from estimate_price import handleBinomial, handleAllMonteCarlo, handleGraphs
from real_life_model import ComplexModel

def main():
    st.title("Options Pricing Model")
    view_option = st.radio("Choose a view:", ("Simple Model", "Real Life Model"))


    # Create an input field
    if view_option == "Simple Model":
        currPrice = st.text_input("Enter the current price:")
        strikePrice = st.text_input("Enter the Strike price:")
        numIter = st.text_input("How many iterations should each simulation have?")
        volatility = st.text_input("How volatile is the stock?")
        numSims = st.text_input("How many simulations do you want to run?")

        if "model" in st.session_state:
            del st.session_state["model"]
        if "symbol_valid" in st.session_state:
            del st.session_state["symbol_valid"]

        # Create a button
        if st.button("Submit Simple Model"):
            validInp = True

            try:
                currPrice = (int) (currPrice)
                strikePrice = (int) (strikePrice)
                numIter = (int) (numIter)
                volatility = (int) (volatility)
                numSims = (int) (numSims)

                assert (currPrice > 0 and strikePrice > 0 and numIter > 0 and volatility > 0 and numSims > 0)
            except:
                st.write("Enter Valid Integers Into All Fields")
                validInp = False

            if (validInp):
                st.write("Binomial Method Estimation: " + str(handleBinomial(currPrice, strikePrice, numIter, volatility)))
                monteCarloText = st.empty()
                monteCarloText.text("Monte Carlo Estimation: Loading...")
                monteCarloText.text("Monte Carlo Estimation: " + str(handleAllMonteCarlo(currPrice, strikePrice, numIter, volatility, numSims)))
                fig = handleGraphs(currPrice, strikePrice, numIter, volatility, numSims, True, True)
                st.pyplot(fig)
    else:
        tickerInp = st.text_input("Enter a valid ticker Symbol:")
        if st.button("Submit Symbol"):
            try:
                model = ComplexModel(tickerInp)
                st.session_state["model"] = model  # Store the model in session state
                st.session_state["symbol_valid"] = True  # Indicate symbol is valid
            except:
                st.write("Enter a valid ticker Symbol")
                st.session_state["symbol_valid"] = False

        if st.session_state.get("model", False):
            model = st.session_state["model"]
            st.write(model.data.iloc[::5])

        # Only display the date input fields if the symbol was valid
        if st.session_state.get("symbol_valid", False):
            st.write(
                "Write the following dates in the format YEAR-MM-DD. Make sure it's between Jan 1 2023 and Oct 1 2024")

            col1, col2 = st.columns(2)
            begin_date = col1.text_input("Begin Date", key="begin_date")
            end_date = col2.text_input("End Date", key="end_date")
            numSims = text_input("How Many Simulations?", key="numSims")
            strikePrice = text_input("Enter Strike price (exclude $):", key="strike_price")
            if st.button("Submit Symbol", key="new"):
                # try:
                start = datetime.date(int(begin_date[0:4]), int(begin_date[5:7]), int(begin_date[8:10]))
                end = datetime.date(int(end_date[0:4]), int(end_date[5:7]), int(end_date[8:10]))
                days_between = (end - start).days

                model = st.session_state["model"]
                st.write(model.handleAllMonteCarlo(begin_date, end_date, (int) (numSims), (int) (strikePrice)))
                st.write(model.binomialResult(begin_date, end_date, (int)(strikePrice)))
                st.write(model.blackScholes(begin_date, end_date, (int)(strikePrice)))
                # st.write(model.getRiskFreeIntrestRate(begin_date))
                fig = model.handleRealGraphs(begin_date, end_date, (int) (numSims), (int) (strikePrice))
                st.pyplot(fig)
                # except:
                #     st.write("kys")

if __name__ == "__main__":
    main()