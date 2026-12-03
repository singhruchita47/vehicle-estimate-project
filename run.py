"""
Vehicle Price Estimation and Market Insights
Project Entrypoint & Orchestrator
"""

import os
import sys
import argparse

def main():
    parser = argparse.ArgumentParser(description="Vehicle Price Estimation and Market Insights Platform")
    parser.add_argument('--preprocess', action='store_true', help="Run data cleaning and feature engineering")
    parser.add_argument('--train', action='store_true', help="Train and benchmark regression models")
    parser.add_argument('--insights', action='store_true', help="Recompute market insights cache")
    parser.add_argument('--all', action='store_true', help="Run preprocessing, training, insights and start app")
    parser.add_argument('--port', type=int, default=5000, help="Web application port (default: 5000)")
    
    args = parser.parse_args()

    if args.preprocess or args.all:
        from src.preprocess import clean_car_dataset
        clean_car_dataset()
        
    if args.train or args.all:
        from src.train_models import train_and_evaluate_models
        train_and_evaluate_models()
        
    if args.insights or args.all:
        from src.analytics import compute_market_insights
        compute_market_insights()
        
    print(f"\n[*] Starting AutoValuate Web Application on http://127.0.0.1:{args.port} ...")
    from app import app
    app.run(host='127.0.0.1', port=args.port, debug=True)

if __name__ == '__main__':
    main()
