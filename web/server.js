const express = require('express');
const axios = require('axios');
const path = require('path');

const app = express();
const PORT = 3000;
const PYTHON_API_URL = 'http://localhost:5000';

// Middleware
app.use(express.json());
app.use(express.urlencoded({ extended: true }));
app.use(express.static('public'));
app.set('view engine', 'ejs');
app.set('views', path.join(__dirname, 'views'));

// Routes
app.get('/', async (req, res) => {
    try {
        // Get categories from Python API
        const response = await axios.get(`${PYTHON_API_URL}/categories`);
        const categories = response.data.categories;
        
        res.render('index', { 
            categories,
            result: null,
            error: null
        });
    } catch (error) {
        console.error('Error fetching categories:', error.message);
        res.render('index', { 
            categories: ['Thời trang khác', 'Đồ ăn khác', 'Mỹ phẩm khác', 'Đồ điện tử khác', 'Khác'],
            result: null,
            error: 'Không thể kết nối với API Python. Vui lòng kiểm tra xem Flask server đã chạy chưa.'
        });
    }
});

app.post('/predict', async (req, res) => {
    try {
        const { name, category, store_name, original_price, price_to_test, rating, comment_count, strategy } = req.body;

        // Validate required input
        if (!name || !category || !store_name || !original_price) {
            throw new Error('Vui lòng điền đầy đủ thông tin bắt buộc (tên, danh mục, cửa hàng, giá gốc)');
        }

        // Prepare data for Python API
        const apiData = {
            name: name,
            category_group_processed: category,
            store_name: store_name,
            original_price: parseFloat(original_price)
        };

        // Optional: price_to_test
        if (price_to_test && price_to_test !== '') {
            apiData.price_to_test = parseFloat(price_to_test);
        }

        // Optional: rating and comment_count
        if (rating && rating !== '') {
            apiData.rating = parseFloat(rating);
        }
        if (comment_count && comment_count !== '') {
            apiData.comment_count = parseInt(comment_count);
        }
        
        // Strategy selection (default: balanced)
        apiData.strategy = strategy && ['aggressive', 'balanced', 'conservative'].includes(strategy) ? strategy : 'balanced';

        // Call Python API
        const response = await axios.post(`${PYTHON_API_URL}/predict`, apiData);

        // Get categories for re-rendering
        const categoriesResponse = await axios.get(`${PYTHON_API_URL}/categories`);
        const categories = categoriesResponse.data.categories;

        res.render('index', {
            categories,
            result: response.data,
            error: null,
            formData: req.body
        });

    } catch (error) {
        console.error('Prediction error:', error.message);

        // Get categories for re-rendering
        let categories = ['Thời trang khác', 'Đồ ăn khác', 'Mỹ phẩm khác', 'Đồ điện tử khác', 'Khác'];
        try {
            const categoriesResponse = await axios.get(`${PYTHON_API_URL}/categories`);
            categories = categoriesResponse.data.categories;
        } catch (e) {
            // Use default categories
        }

        res.render('index', {
            categories,
            result: null,
            error: error.response?.data?.error || error.message || 'Có lỗi xảy ra khi dự đoán',
            formData: req.body
        });
    }
});

// Health check endpoint
app.get('/health', async (req, res) => {
    try {
        const response = await axios.get(`${PYTHON_API_URL}/health`);
        res.json({
            express_status: 'ok',
            python_api: response.data
        });
    } catch (error) {
        res.status(503).json({
            express_status: 'ok',
            python_api: 'unavailable',
            error: error.message
        });
    }
});

app.listen(PORT, () => {
    console.log(`🚀 Express server đang chạy tại http://localhost:${PORT}`);
    console.log(`📊 Đảm bảo Python Flask API đang chạy tại ${PYTHON_API_URL}`);
});

