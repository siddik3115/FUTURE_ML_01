from prophet import Prophet
import pandas as pd

class SalesForecaster:
    def __init__(self, seasonality_mode='additive', yearly_seasonality=True, weekly_seasonality=True):
        """
        Initializes the Prophet model wrapper.
        """
        self.model = Prophet(
            seasonality_mode=seasonality_mode,
            yearly_seasonality=yearly_seasonality,
            weekly_seasonality=weekly_seasonality,
            interval_width=0.95 # 95% confidence interval
        )
        self.is_fitted = False

    def fit(self, df):
        """
        Fits the Prophet model on the provided dataframe.
        DataFrame must have 'ds' (date) and 'y' (value) columns.
        """
        if not isinstance(df['ds'].iloc[0], pd.Timestamp):
            df['ds'] = pd.to_datetime(df['ds'])
            
        self.model.fit(df)
        self.is_fitted = True

    def predict(self, periods=30, freq='D'):
        """
        Generates a forecast for the specified number of periods.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction.")
            
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        forecast = self.model.predict(future)
        return forecast

    def get_components(self, forecast):
        """
        Extracts trends and seasonality components.
        """
        # Usually handled by model.plot_components, but we can return dataframes too
        return self.model.predict(forecast)
