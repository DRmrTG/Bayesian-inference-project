############################################################################
############################################################################
###                                                                      ###
###                Project Assignment Bayesian Inference                 ###
###                       Project 2: Birth year                          ###
############################################################################
############################################################################

set.seed(123)

# Load required packages

rm(list = ls())
library(rjags)
library(coda)
library(mcmcplots)
library(ggplot2)
library(gridExtra)
library(reshape2)
library(stringr)

options(scipen = 999) # avoid scientific notation

# Set working directory
setwd("C:/Users/olivipi/OneDrive - Cronos/Documents/MyMy/Master of Statistics and Data Science/Concepts of Bayesian Data Analysis G0B74a/Project")

##################################################################
##                       Data preparation                       ##
##################################################################

# Load data

# The table summarizes, based on a survey, the number of children that
# had at least one dose of the Varicella vaccine. 

# - Geography: information is provided for 3 regions of the US
# - BirthYear: birth cohort (2011-2020)
# - Vaccinated: the number of vaccinated children  
# - SampleSize:  the number of children in the survey  

project2_birthyear <- read.table(file = 'project2_birthyear.csv', header = T, sep = ';')

# Question 1. Investigate whether there is a change in the vaccination coverage over
#             time in the years 2011-2019 using the model Yij ∼ Binom(πij , Nij )
#             with logit(πij ) = β0 + β1 ∗ BirthYearj
#             where i is the location, j is birth cohort and πij is the vaccination coverage. 
#             Assume non-informative priors for the parameters to be estimated.
#             Write the code in BUGS language.

data_birthyear <- project2_birthyear[project2_birthyear$BirthYear!=2020,] 

# For analyzing the change in vaccination coverage over time using a Bayesian logistic regression, 
# you would first define the model in the BUGS language. We will use a logistic model where
# the log odds of the proportion of vaccinated children are modeled as a linear function of birth year.
# Here's the BUGS model for the logistic regression:

# model1: change in the vaccination coverage over time

cat("model
  {
    # model
    for (i in 1:N) {  # N is the total number of data points
      Vaccinated[i] ~ dbin(p[i], SampleSize[i])  # Binomial likelihood
      logit(p[i]) <- beta0 + beta1 * (BirthYear[i] - 2011)  # Linear predictor
    }
    
    # priors
    beta0 ~ dnorm(0, 1.0E-6)  # Non-informative prior for the intercept
    beta1 ~ dnorm(0, 1.0E-6)  # Non-informative prior for the slope
    
  }",file="model1.txt")

# Explanation:
# 
# dbin(p[i], SampleSize[i]): The number of vaccinated children follows a binomial 
# distribution, where p[i] is the probability of a child being vaccinated.
# logit(p[i]): The logistic transformation of the probability.
# beta0, beta1: Coefficients for the intercept and the slope of the birth year.
# dnorm(0, 1.0E-6): Specifies non-informative normal priors for the coefficients, 
# centered at 0 with a very large variance, indicating little prior knowledge.


# Question 2. Run the MCMC method and check convergence of the MCMC chains.
#             Give the details on how you checked convergence.

# To execute the model and check the convergence of MCMC chains, 
# we use the rjags package in R. 
# The following R code sets up and runs the model, followed by convergence diagnostics:

# Assuming data is loaded into R with variables Vaccinated, SampleSize, BirthYear
data_list1 <- list(Vaccinated = as.numeric(data_birthyear$Vaccinated), 
                   SampleSize = as.numeric(data_birthyear$SampleSize), 
                   BirthYear = as.numeric(data_birthyear$BirthYear), 
                   N = nrow(data_birthyear))

# Model1 - MCMC Run 1

# Initial values
init_values1 <- list(beta0=0,beta1=0)

# Setting up the JAGS model
jags_model1 <- jags.model(file = "model1.txt", data = data_list1, inits = init_values1,
                          n.chains = 3, n.adapt = 500)
# Burn-in
update(jags_model1, 1000)

# Monitoring convergence and sampling
samples1 <- coda.samples(jags_model1, variable.names = c("beta0", "beta1"), n.iter = 5000)
model1.mcmc <- as.mcmc.list(samples1)

# Convergence diagnostics
summary(samples1)
plot(samples1)
mcmcplot(model1.mcmc,dir=getwd())

# Traceplots: the trace plots indicate that there is still some improvement (thick pen test).

# Autocorrelation plots of all parameters indicate an autocorrelation of a high order (with a lag 15).

# Understanding and addressing autocorrelation is crucial because high autocorrelation 
# can affect the efficiency of the MCMC algorithm and may lead to underestimation of uncertainty in parameter estimates.

# Interpretation:
# - Rapid Decay: If autocorrelation decreases quickly as lag increases, it indicates good mixing and faster convergence. This is generally desired.
# - Slow Decay: Persistent high autocorrelation suggests that successive samples are strongly correlated. 
#   This may indicate that the chain is not exploring the parameter space efficiently, leading to slower convergence.
# 
# Impact of High Autocorrelation:
# - Underestimation of Uncertainty: High autocorrelation leads to a lower effective sample size, 
#   which, in turn, results in wider confidence intervals and underestimation of the uncertainty associated with parameter estimates.
# - Inefficient Sampling: MCMC chains with high autocorrelation take longer to explore the parameter space effectively, leading to inefficient sampling.
# 
# Reducing High Autocorrelation:
# - Thinning: Thinning involves keeping only every kth sample (where k is a positive integer) to reduce autocorrelation. 
#   However, thinning reduces the effective sample size, so it's a trade-off between autocorrelation reduction and retaining useful information.
# - Increasing Iterations: Running the MCMC simulation for more iterations can help reduce autocorrelation by allowing the chain 
#   to explore the parameter space more thoroughly.

gelman.diag(samples1)

# Potential scale reduction factors:
#   
#       Point est. Upper C.I.
# beta0          1          1
# beta1          1          1
# 
# Multivariate psrf
# 
# 1

# The Gelman-Rubin statistic is a crucial diagnostic tool in Bayesian analysis for 
# assessing the convergence of MCMC simulations. A value close to 1.0 indicates 
# convergence. Although this statistic indicates convergence, we still have autocorrelation
# that we should eliminate.

effectiveSize(samples1)

# beta0    beta1 
# 1464.957 1384.517 


# To eliminate autocorrelation the thinning factor will be increased in the next run to 15.
# Also we will increase the number of iterations size to 50000 and burnin to 5000.
# The estimated mean of beta0 lies around 2 and beta1 around 0, so to speed up
# convergence we also decide to change the initial value of beta0 to 2.

# Model1 - MCMC Run 2

# Initial values
init_values1 <- list(beta0=2,beta1=0)

# Setting up the JAGS model
jags_model1 <- jags.model(file = "model1.txt", data = data_list1, inits = init_values1,
                          n.chains = 3, n.adapt = 500)

# Burn-in
update(jags_model1, 5000)

# Monitoring convergence and sampling
samples1 <- coda.samples(jags_model1, variable.names = c("beta0", "beta1"), n.iter = 50000, thin = 15)
model1.mcmc <- as.mcmc.list(samples1)

# Convergence diagnostics
plot(model1.mcmc)
mcmcplot(model1.mcmc,dir=getwd())

# Traceplots: the thick pen test on the trace plots indicates convergence.
# Autocorrelation plots of all parameters indicate quasi 0 autocorrelation.

gelman.diag(model1.mcmc)
# 
# Potential scale reduction factors:
#   
#       Point est. Upper C.I.
# beta0          1          1
# beta1          1          1
# 
# Multivariate psrf
# 
# 1

# The Gelman-Rubin statistic equals 1.0 indicating good convergence.

effectiveSize(model1.mcmc)

# beta0    beta1 
# 8892.042 9032.901 


# Question 3. Make a plot of the posterior densities and give summary measures of
#             the posterior distributions of the parameters of interest. Interpret the
#             results.

# Plotting posterior densities
plot(model1.mcmc)
mcmcplot(model1.mcmc,dir=getwd())
plot(model1.mcmc, trace=TRUE, density = FALSE)   
plot(model1.mcmc, trace=FALSE, density = TRUE)  

# Posterior summary statistics
print(summary(model1.mcmc))

# Iterations = 5515:55495
# Thinning interval = 15 
# Number of chains = 3 
# Sample size per chain = 3333 
# 
# 1. Empirical mean and standard deviation for each variable,
# plus standard error of the mean:
#   
#           Mean      SD  Naive SE Time-series SE
# beta0 2.199838 0.07665 0.0007666      0.0008163
# beta1 0.001184 0.01586 0.0001586      0.0001669
# 
# 2. Quantiles for each variable:
#   
#          2.5%      25%      50%     75%   97.5%
# beta0  2.0500  2.14762 2.200173 2.25094 2.35332
# beta1 -0.0305 -0.00946 0.001381 0.01183 0.03186

# log(pij/1-pij) = 2.20 + 0.001 (Birthyear - 2011)
# this gives for birthyear 2012: log(pij/1-pij) = 2.20 + 0.001 (2012-2011)
# resulting in pij/1-pij = 9.034. The probability of being vaccinated is 9 times 
# the probability of not being vaccinated. 
# The 95% Credible Interval of beta1 includes 0 indicating that the odds 
# do not signifantly differ by Birthyear. 

HPDinterval(model1.mcmc)

# For each of the three chains, the 95% HPD interval is given for each parameter.

# [[1]]
#             lower      upper
# beta0  2.05292286 2.35272269
# beta1 -0.02892666 0.03288759

# attr(,"Probability")
# [1] 0.949895
# 
# [[2]]
#             lower      upper
# beta0  2.04606994 2.35289705
# beta1 -0.03036682 0.03206469

# attr(,"Probability")
# [1] 0.949895
# 
# [[3]]
#             lower      upper
# beta0  2.04364761 2.33795165
# beta1 -0.02957563 0.03197159

# attr(,"Probability")
# [1] 0.949895

# In each of the chains 0 is not included in the the 95% HPD interval of beta0 
# indicating that beta0 significant differs from 0. However, 0 is included in 
# the the 95% HPD interval of beta1 indicating that the Birthyear has no significant 
# impact on the odds ratio of the vaccination coverage.

# Question 4. Model with Location-Specific Effects
 
# a) Investigate whether the vaccination coverage trends are distinct at 
#    the different locations by adding a location-specific intercept and slope:
#    logit(πij ) = β0i + β1i ∗ BirthYearj
#    Use data from the years 2011-2019. Assume non-informative priors
#    for the parameters to be estimated. Write the code in BUGS language.
# b) Check convergence of the MCMC chains. 
#    (In this case, give a summary of the results of your checks of convergence).

## 4.a) vaccination coverage distinct at the different locations
##      model2: location-specific intercept and slope)

# For analyzing location-specific trends in vaccination coverage using a Bayesian 
# logistic regression model with separate intercepts and slopes for each location, 
# the BUGS code needs to account for these variations:

cat("model
  {
    # priors
    for (g in 1:3) {
      beta0[g] ~ dnorm(0, 1.0E-6)
      beta1[g] ~ dnorm(0, 1.0E-6)
    }
  
    # model
    for (i in 1:N) {
      Vaccinated[i] ~ dbin(p[i], SampleSize[i])
      logit(p[i]) <- beta0[Geography[i]] + beta1[Geography[i]] * (BirthYear[i] - 2011)
    }
    
    # positive betas (Q5)
    increase_coverage <- step(beta1)
    
    # coverage pij by geo g and birthyear b (Q6)
    # g: Georgia = 1; Mississippi = 2; Wisconsin = 3
    for (g in 1:3) {
      for (b in BirthYear_idx) {
        logit(pij[g,b]) <- beta0[g] + beta1[g] * (BirthYear_idx[b-2011+1] - 2011)
      }
    }
    
    # coverage pij by geo g and birthyear 2019 (Q8)
    # Georgia = 1; Mississippi = 2; Wisconsin = 3
    ratio_coverage_2019_1_2 = pij[1,2019]/pij[2,2019]
    ratio_coverage_2019_1_3 = pij[1,2019]/pij[3,2019]
    ratio_coverage_2019_2_3 = pij[2,2019]/pij[3,2019]
    

  }",file="model2.txt")

# Explanation:
# 
# Geography[i]: Categorical variable indicating the location for each observation.
# beta0[g] and beta1[g]: Separate coefficients for each geography to capture different intercepts and slopes.

# Preparing data
data_list2 <- list(Vaccinated = as.numeric(data_birthyear$Vaccinated), 
                   SampleSize = as.numeric(data_birthyear$SampleSize), 
                   BirthYear = as.numeric(data_birthyear$BirthYear), 
                   BirthYear_idx = as.numeric(unique(data_birthyear$BirthYear)),
                   Geography = as.numeric(factor(data_birthyear$Geography)),
                   N = nrow(data_birthyear))

# Geography indices: Georgia = 1; Mississipi = 2; Wisconsin = 3

# Model2 - MCMC Run 1

# Initial values
init_values2 = list(list(beta0=rep(0,3),
                         beta1=rep(0,3),
                         .RNG.name="base::Wichmann-Hill",.RNG.seed=123),
                    list(beta0=rep(0,3),
                         beta1=rep(0,3),
                         .RNG.name="base::Marsaglia-Multicarry",.RNG.seed=123),
                    list(beta0=rep(0,3),
                         beta1=rep(0,3),
                         .RNG.name="base::Super-Duper",.RNG.seed=123))

# Setting up the model
jags_model2 <- jags.model(file = "model2.txt", data = data_list2, inits = init_values2,
                          n.chains = 3, n.adapt = 500)

# Burn-in phase
update(jags_model2, 1000)

# Sampling
samples2 <- coda.samples(jags_model2, n.iter = 5000, variable.names = c("beta0", "beta1","increase_coverage","pij"))
model2.mcmc <- as.mcmc.list(samples2)


# 4.b) Check convergence of the MCMC chains. 
#      (In this case, give a summary of the results of your checks of convergence).

# plot(model2.mcmc)
mcmcplot(model2.mcmc,dir=getwd())
# gelman.diag(model2.mcmc)
effectiveSize(model2.mcmc)

# Traceplots: the trace plots indicate that there is still some improvement (thick pen test).

# Autocorrelation plots of all parameters indicate an autocorrelation of a high order (with an overall max lag 15).

# To eliminate autocorrelation the thinning factor will be increased in the next run to 15.
# Also we will increase the number of iterations size to 50000 and burnin to 5000.

# Model2 - MCMC Run 2

# Sampling
samples2 <- coda.samples(jags_model2, variable.names = c("beta0", "beta1","increase_coverage","pij"), n.iter = 50000, thin = 15)
model2.mcmc <- as.mcmc.list(samples2)

#plot(model2.mcmc)
mcmcplot(model2.mcmc,dir=getwd())
# gelman.diag(model2.mcmc)
effectiveSize(model2.mcmc)

# Traceplots: the thick pen test on the trace plots indicates convergence.
# Autocorrelation plots of all parameters indicate quasi 0 autocorrelation.

# Question 5. Give the probability (a posteriori) that there is an increase in 
# vaccination coverage (per location). 

model2.mcmc.sum <- summary(model2.mcmc)
model2.mcmc.stats <-model2.mcmc.sum[names(model2.mcmc.sum)]
print(model2.mcmc.stats$statistics)
print(model2.mcmc.stats$quantiles)

#                             Mean          SD      Naive SE Time-series SE
# increase_coverage[1]  0.26942694 0.443684294 0.00443706480  0.00443669616
# increase_coverage[2]  0.97229723 0.164128062 0.00164136269  0.00164146410
# increase_coverage[3]  0.11061106 0.313665576 0.00313681261  0.00317668369

# The probability (a posteriori) that there is an increase in vaccination coverage for Georgia is 0.27 (not significant, 95% CI).
# The probability (a posteriori) that there is an increase in vaccination coverage for Mississipi is 0.97 (significant, 95% CI).
# The probability (a posteriori) that there is an increase in vaccination coverage for Wisconsin is 0.11 (not significant, 95% CI).

# Question 6. Make a plot of the estimated coverage (per location and birth year),
#             including the uncertainty on the estimates. Include also the observed
#             vaccination proportion in the plot. 


df_model2.mcmc <- as.data.frame(model2.mcmc[[1]]) # take chain 1 (but perhaps merge 3 chains?)

est_pij <- df_model2.mcmc[,10:36]
column_list <- colnames(est_pij)

# add observed vaccination proportion
data_birthyear$pij <- data_birthyear$Vaccinated/data_birthyear$SampleSize

# sort by birthyear and geo
data_birthyear$geo <- as.numeric(factor(data_birthyear$Geography))
data_birthyear_srt <- data_birthyear[order(data_birthyear$BirthYear, data_birthyear$geo),]

# make column names usable for ggplot
column_list_new <- str_replace_all(column_list, "[^[:alnum:]]", "_") # remove all special chars from column names
column_list_new <- str_replace_all(column_list_new, "_1_", "_Georgia_") 
column_list_new <- str_replace_all(column_list_new, "_2_", "_Mississippi_")
column_list_new <- str_replace_all(column_list_new, "_3_", "_Wisconsin_")
column_list_new <- str_sub(column_list_new, end = -2)

# rename columns of data frame to plot
names(est_pij) <- column_list_new

# Define the key numbers for each column
obs_pij <- data_birthyear_srt$pij
names(obs_pij) <- colnames(est_pij)

# Create a function to generate density plots with a vertical line

plot_density_with_line <- function(data, column, line_value) {
  ggplot(data, aes_string(x = column)) +
    geom_density(fill = "blue", alpha = 0.5) +
    geom_vline(xintercept = line_value, color = "red", size=1) +
    labs(title = paste(column),
         x = "", y = "") +
    scale_x_continuous(limits = c(0.8, 1),breaks = seq(0.8, 1, by = 0.05), minor_breaks = NULL) +
    scale_y_continuous(limits = c(0,100),breaks = seq(0, 100, by = 20), minor_breaks = NULL) +
    theme_minimal()+theme(plot.title = element_text(size = 7))+theme(plot.title = element_text(hjust = 0.5))+
    theme(axis.text=element_text(size=5))
}


# Generate the plots
plots <- lapply(names(est_pij), function(column) {
  plot_density_with_line(est_pij, column, obs_pij[column])
})

# Arrange the plots in a single vertical column
grid.arrange(grobs = plots, ncol = 3)


# Question 7. Investigate whether the observed number of vaccinated children in 2020
#             is in line with the expectations from earlier years. For this, compare
#             the observed number of vaccinated children in 2020 with the prediction
#             intervals for number of vaccinated children in 2020.

cat("model
  {
    # priors
    for (g in 1:3) {
      beta0[g] ~ dnorm(0, 1.0E-6)
      beta1[g] ~ dnorm(0, 1.0E-6)
    }
  
    # model
    for (i in 1:N) {
      Vaccinated[i] ~ dbin(p[i], SampleSize[i])
      logit(p[i]) <- beta0[Geography[i]] + beta1[Geography[i]] * (BirthYear[i] - 2011)
    }
    
    # positive betas (Q5)
    increase_coverage <- step(beta1)
    
    # coverage pij by geo g and birthyear b (Q6)
    # g: Georgia = 1; Mississippi = 2; Wisconsin = 3
    for (g in 1:3) {
      for (b in BirthYear_idx) {
        logit(pij[g,b]) <- beta0[g] + beta1[g] * (BirthYear_idx[b-2011+1] - 2011)
      }
    }
    
    # estimated number of vaccinated children in 2020 (Q7)
    # Georgia = 1; Mississippi = 2; Wisconsin = 3
    vaccinated_1_2020 <- pij[1,2020] * 188
    vaccinated_2_2020 <- pij[2,2020] * 181
    vaccinated_3_2020 <- pij[3,2020] * 177  
    
    # coverage pij by geo g and birthyear 2019 (Q8)
    # Georgia = 1; Mississippi = 2; Wisconsin = 3
    ratio_coverage_2019_1_2 = pij[1,2019]/pij[2,2019]
    ratio_coverage_2019_1_3 = pij[1,2019]/pij[3,2019]
    ratio_coverage_2019_2_3 = pij[2,2019]/pij[3,2019]
   

  }",file="model3.txt")

data_birthyear <- project2_birthyear

# change vaccinated NA for 2020 for Georgia / Mississipi / Winconsin
data_birthyear[data_birthyear$BirthYear==2020, "Vaccinated"]<- NA

data_list3 <- list(Vaccinated =as.numeric(data_birthyear$Vaccinated), 
                   SampleSize =as.numeric(data_birthyear$SampleSize), 
                   BirthYear = as.numeric(data_birthyear$BirthYear), 
                   BirthYear_idx = as.numeric(unique(data_birthyear$BirthYear)),
                   Geography = as.numeric(factor(data_birthyear$Geography)),
                   N = nrow(data_birthyear))

# Setting up the model
jags_model3 <- jags.model(file = "model3.txt", data = data_list3, inits = init_values2,
                          n.chains = 3, n.adapt = 500)
# Burn-in phase
update(jags_model3, 1000)

# Sampling
samples3 <- coda.samples(jags_model3, variable.names = c("beta0", "beta1","increase_coverage","pij",
                                                         "vaccinated_1_2020", "vaccinated_2_2020","vaccinated_3_2020"),
                         n.iter = 50000, thin= 15)
model3.mcmc <- as.mcmc.list(samples3)

# Check convergence
mcmcplot(model3.mcmc,dir=getwd())

# Compare the observed number of vaccinated children in 2020 with the prediction
# intervals for number of vaccinated children in 2020.

model3.mcmc.sum <- summary(model3.mcmc)
print(model3.mcmc.sum)

# 2. Quantiles for each variable:

# 95% Prediction interval  
#                            2.5%     97.5%    observed number of vaccinated children
# vaccinated_1_2020    164.078202 174.16055    165 -> included for Georgia
# vaccinated_2_2020    161.728070 169.62272    161 -> not included for Mississippi
# vaccinated_3_2020    149.177936 160.35592    156 -> included for Wisconsin

# Except for Mississippi, the observed number of vaccinated children in 2020
# are in line with the expectations from earlier years, i.e. the observed
# number of vaccinated children is included in the 95% prediction intervals. 

# HPDinterval(model3.mcmc)
# [[1]]
#                              lower        upper
# vaccinated_1_2020    164.496110028 174.37649964
# vaccinated_2_2020    161.871248818 169.74841268
# vaccinated_3_2020    149.389699224 160.58997990
# attr(,"Probability")
# [1] 0.949895
# 
# [[2]]
#                              lower        upper
# vaccinated_1_2020    164.321486723 174.34809230
# vaccinated_2_2020    162.195796705 169.78922394
# vaccinated_3_2020    149.510669836 160.41935423
# attr(,"Probability")
# [1] 0.949895
# 
# [[3]]
#                               lower        upper
# vaccinated_1_2020    163.9707219768 173.93234419
# vaccinated_2_2020    162.1964508017 169.97106892
# vaccinated_3_2020    149.3452110640 160.44177389
# attr(,"Probability")
# [1] 0.949895


# Question 8. Make pairwise comparisons of the vaccination coverage in 2019 
#             by estimating the ratio of the vaccination coverage in 2019 in two locations.
#             Interpret the results.

# Sampling
samples4 <- coda.samples(jags_model3, variable.names = c("beta0", "beta1","increase_coverage","pij",
                                                         "ratio_coverage_2019_1_2",
                                                         "ratio_coverage_2019_1_3",
                                                         "ratio_coverage_2019_2_3"), n.iter = 50000, thin= 15)
model4.mcmc <- as.mcmc.list(samples4)

# Check convergence
mcmcplot(model4.mcmc,dir=getwd())

# Extracting samples statistics for 2019
model4.mcmc.sum <- summary(model4.mcmc)
print(model4.mcmc.sum)

# 1. Empirical mean and standard deviation for each variable,
# plus standard error of the mean:
#   
#                             Mean       SD   Naive SE Time-series SE
# ratio_coverage_2019_1_2  0.98939 0.016158 0.00016159     0.00016601
# ratio_coverage_2019_1_3  1.02613 0.019895 0.00019896     0.00019942
# ratio_coverage_2019_2_3  1.03725 0.018997 0.00018998     0.00019774
# 
# 2. Quantiles for each variable:
#   
#                              2.5%      25%      50%        75%   97.5%
# ratio_coverage_2019_1_2  0.957494  0.97852  0.98936  1.0001354 1.02135
# ratio_coverage_2019_1_3  0.987792  1.01269  1.02550  1.0392814 1.06659
# ratio_coverage_2019_2_3  1.000758  1.02442  1.03679  1.0495604 1.07595

# The vaccination coverage in 2019 of Georgia is 0.99 times the vaccination coverage in Mississippi in 2019.
# The vaccination coverage in 2019 of Georgia is 1.03 times the vaccination coverage in Wisconsin in 2019.
# The vaccination coverage in 2019 of Mississippi is 1.04 times the vaccination coverage in Wisconsin in 2019.
