from tradingview_scraper.symbols.news import NewsScraper

# Create an instance of the NewsScraper with export options
news_scraper = NewsScraper(export_result=True, export_type='json')

# Retrieve news headlines from a specific provider
news_headlines = news_scraper.scrape_headlines(
    symbol='TSLA',      # Uncomment and specify if needed
    exchange='NASDAQ', # Uncomment and specify if needed
    # provider='newsbtc',  # Specify the news provider
    # area='world',  # Specify the geographical area
    # section='all',  # Specify the section of news
    sort='latest'
)

# Retrieve detailed news content for a specific story
#news_content = news_scraper.scrape_news_content(
#    story_path=news_headlines['data'][0]['storyPath']  # Specify the story path from scraped headlines
#)

print(news_headlines[0])