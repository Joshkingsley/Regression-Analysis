library(TTR)
library(dplyr)
library(zoo)
library(xgboost)

wd <- getwd()
base_dir <- dirname(wd)

train_data_function <- function() {

  data_path <- file.path(base_dir, "data", "OHLC.csv")

  data <- read.csv(data_path, header = TRUE, stringsAsFactors = FALSE, check.names = FALSE)
  
  price_data <- data[, c("close_bid", "close_ask")]
  volume_data <- data[, c("volume_bid", "volume_ask")]

  mid_open  <- (data$open_ask + data$open_bid) / 2
  mid_close <- (data$close_ask + data$close_bid) / 2
  mid_high  <- (data$high_ask + data$high_bid) / 2
  mid_low   <- (data$low_ask + data$low_bid) / 2
  tick_volume <- (data$volume_ask + data$volume_bid)

  imbalance <- (volume_data$volume_bid - volume_data$volume_ask) / (volume_data$volume_bid + volume_data$volume_ask)
  spread <- price_data$close_ask - price_data$close_bid
  mid_price <- (price_data$close_ask + price_data$close_bid) / 2
  
  candle_data_df <- data.frame(
    High = mid_high, Open = mid_open, Close = mid_close, 
    Low = mid_low, Volume = tick_volume, Imbalance = imbalance, Spread = spread
  )
  
  candle_data_df$rsi <- RSI(candle_data_df$Close, n = 14)
  candle_data_df$momentum <- momentum(candle_data_df$Close, n = 14)
  atr_result <- ATR(candle_data_df[, c("High", "Low", "Close")], n = 14)
  candle_data_df$atr <- atr_result[, "atr"]
  
  candle_data_df$returns <- c(0, diff(log(candle_data_df$Close)))
  
  body_size <- abs(candle_data_df$Close - candle_data_df$Open)
  body_size[body_size == 0] <- 0.000001 
  
  upside <- candle_data_df$Close >= candle_data_df$Open
  candle_data_df$wbr <- ifelse(upside,
    ((candle_data_df$High - candle_data_df$Close) + (candle_data_df$Open - candle_data_df$Low)) / body_size,
    ((candle_data_df$High - candle_data_df$Open) + (candle_data_df$Close - candle_data_df$Low)) / body_size
  )

  candle_data_df$future_cum_returns <- lead(candle_data_df$returns, 1)
  
  safe_z <- function(x) {
    s <- sd(x, na.rm = TRUE)
    if (is.na(s) || s == 0) return(0)
    return((tail(x, 1) - mean(x, na.rm = TRUE)) / s)
  }

  candle_data_df <- candle_data_df %>% 
      mutate(
        range = High - Low,
        z_range    = rollapply(range,    width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_volume   = rollapply(Volume,   width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_atr      = rollapply(atr,      width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_momentum = rollapply(momentum, width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_wbr      = rollapply(wbr,      width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_imbalance = rollapply(Imbalance, width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_spread = rollapply(Spread, width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_rsi = (rsi - 50) / 50,
        z_future = rollapply(future_cum_returns, width = 4, FUN = safe_z, fill = NA, align = "right"),
        binary_target = ifelse(lead(candle_data_df$returns, 1) > 0, "1", "0")
      )

  features <- c("z_range", "z_volume", "z_rsi", "z_atr", "z_momentum", "z_wbr", "z_spread", "z_imbalance")
  required_cols <- c(features, "binary_target")
  
  candle_data_df <- candle_data_df[complete.cases(candle_data_df),]

  return(list(CandleData = candle_data_df, model_features = features))
}

test_data_function <- function(train_data) {

    data_path <- file.path(base_dir, "data", "OHLC-test.csv")

    data <- read.csv(data_path, header = TRUE, stringsAsFactors = FALSE, check.names = FALSE)

    price_data <- data[, c("close_bid", "close_ask")]
    volume_data <- data[, c("volume_bid", "volume_ask")]
    
    mid_open  <- (data$open_ask + data$open_bid) / 2
    mid_close <- (data$close_ask + data$close_bid) / 2
    mid_high  <- (data$high_ask + data$high_bid) / 2
    mid_low   <- (data$low_ask + data$low_bid) / 2
    tick_volume <- (data$volume_ask + data$volume_bid)
    
    imbalance <- (volume_data$volume_bid - volume_data$volume_ask) / (volume_data$volume_bid + volume_data$volume_ask)
    spread <- price_data$close_ask - price_data$close_bid
    mid_price <- (price_data$close_ask + price_data$close_bid) / 2
  
    candle_data_df <- data.frame(
      High = mid_high, Open = mid_open, Close = mid_close, 
      Low = mid_low, Volume = tick_volume, Imbalance = imbalance, Spread = spread
    )

    candle_data_df$rsi <- RSI(candle_data_df$Close, n = 14)
    candle_data_df$momentum <- momentum(candle_data_df$Close, n = 14)
    atr_res <- ATR(candle_data_df[, c("High", "Low", "Close")], n = 14)
    candle_data_df$atr <- atr_res[, "atr"]

    body_size <- abs(candle_data_df$Close - candle_data_df$Open)
    body_size[body_size == 0] <- 0.000001 
  
    upside <- candle_data_df$Close >= candle_data_df$Open
    candle_data_df$wbr <- ifelse(upside,
      ((candle_data_df$High - candle_data_df$Close) + (candle_data_df$Open - candle_data_df$Low)) / body_size,
      ((candle_data_df$High - candle_data_df$Open) + (candle_data_df$Close - candle_data_df$Low)) / body_size
    )
    
    safe_z <- function(x) {
      s <- sd(x, na.rm = TRUE)
      if (is.na(s) || s == 0) return(0)
      return((tail(x, 1) - mean(x, na.rm = TRUE)) / s)
    }

    candle_data_df <- candle_data_df %>% 
      mutate(
        range = High - Low,
        z_range    = rollapply(range,    width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_volume   = rollapply(Volume,   width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_atr      = rollapply(atr,      width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_momentum = rollapply(momentum, width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_wbr      = rollapply(wbr,      width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_imbalance = rollapply(Imbalance, width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_spread = rollapply(Spread, width = 14, FUN = safe_z, fill = NA, align = "right"),
        z_rsi      = (rsi - 50) / 50
      )
    
    candle_data_df <- candle_data_df[complete.cases(candle_data_df[, c("rsi", "atr")]), ]
    return(list(CandleData = candle_data_df, model_features = train_data$model_features))
}

model_function <- function(train_data) {
    candles  <- train_data$CandleData
    features <- train_data$model_features

    x <- as.matrix(candles[, features])
    y <- candles$binary_target


    train_end_idx <- 0.8 * (nrow(x))
    
    if(train_end_idx <= 0) stop("Not enough valid data rows after cleaning NaN/Inf values.")

    x_train <- x[1:train_end_idx, ]
    y_train <- y[1:train_end_idx]
    
    x_test  <- x[(train_end_idx + 1):nrow(x), ]
    y_test  <- y[(train_end_idx + 1):nrow(x)]

    library(xgboost)
    
    dtrain <- xgb.DMatrix(data = x_train, label = y_train)
    
    xgb_model <- xgboost(
        data = dtrain, 
        objective = "binary:logistic", 
        nrounds = 500, 
        max_depth = 4, 
        eta = 0.1, 
        eval_metric = "logloss",
        verbose = 1
    )

    predictions_probs <- predict(xgb_model, x_test)
    #accuracy <- mean(sign(predictions) == sign(y_test), na.rm = TRUE)
    predictions <- ifelse(predictions_probs > 0.5, 1, 0)
    accuracy <- mean(predictions == y_test)

    paste(accuracy * 100,"%" )



    return(list(
        model = xgb_model, 
        Accuracy = accuracy, 
        TestData = y_test, 
        Pred = predictions
    ))
}

export_for_rl_training <- function() {
  
  test_data <- test_data_function(train_data)
  df <- test_data$CandleData
  features <- test_data$model_features
  model_res <- model_function(train_data)

  paste("Model Accuracy: ", model_res$Accuracy * 100,"%")

  full_matrix <- as.matrix(df[, features])
  xgb_prob <- predict(model_res$model, full_matrix)
  df$xgb_pred <- ifelse(xgb_prob > 0.5, 1, 0)
  
  keep_cols <- c("Open", "High", "Low", "Close", features, "xgb_pred")
  final_df <- df[, keep_cols]

  export_path <- file.path(base_dir, "signals", "RL-Training.csv")
  
  write.csv(final_df, export, row.names = FALSE)
  print("\n\nData exported for Python RL training.\n\n")
}

train_data <- train_data_function()
model_res <- model_function(train_data)
export_for_rl_training()

prediction_function <- function(train_data){
    data_list <- test_data_function(train_data)
    model_res <- model_function(train_data)
    
    candles <- data_list$CandleData
    test_matrix <- as.matrix(candles[, data_list$model_features])
    test_matrix[!is.finite(test_matrix)] <- 0
    
    predictions <- predict(model_res$model, test_matrix)
    last_pred <- tail(predictions, 20)
    acc_candles <- data_list$CandleData$z_future[(nrow(predictions) - 20):nrow(predictions)]

    
    accuracy <- mean(sign(last_pred) == sign(acc_candles), na.rm = TRUE)

    lower_threshold <- quantile(predictions, 0.35, na.rm = TRUE)
    upper_threshold <- quantile(predictions, 0.65, na.rm = TRUE)
    
    curr_price <- tail(candles$Close, 1)
    curr_atr   <- tail(candles$atr, 1)
    
    sl_dist <- curr_atr * 1.5
    tp_dist <- curr_atr * 4.5
    
    sl <- NA
    tp <- NA
    signal <- "None"

    if (last_pred >= upper_threshold) {
        signal <- "BUY"
        sl <- curr_price - sl_dist
        tp <- curr_price + tp_dist
    } else if (last_pred <= lower_threshold) {
        signal <- "SELL"
        sl <- curr_price + sl_dist
        tp <- curr_price - tp_dist
    }
    
    signal_df <- data.frame(
        Timestamp = Sys.time(), 
        Price = curr_price,
        Signal = signal, 
        Predicted_Z = last_pred,
        SL = sl, 
        TP = tp,
        ATR = curr_atr
    )
    
    existing <- read.csv(file_path) 
    combined <- rbind(existing, signal_df)
    write.csv(combined, file_path, row.names = FALSE)
    print(signal_df)
    print(accuracy)
    return(signal)
}
