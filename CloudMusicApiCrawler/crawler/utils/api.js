const fs = require('fs');
const path = require('path');
const originalApi = require('../../main');

/**
 * 随机生成一个中国大陆的可信 IP 地址
 */
function getRandomMainlandIP() {
    const mainlandIPs = [
        '116.25.146.',  // 广东深圳
        '121.14.77.',   // 广东广州
        '223.73.136.',  // 广东珠海
        '113.108.139.', // 广东深圳
        '180.163.18.',  // 上海
        '218.17.209.',  // 广东深圳
        '111.206.145.', // 北京
        '27.184.133.'   // 河北石家庄
    ];
    const prefix = mainlandIPs[Math.floor(Math.random() * mainlandIPs.length)];
    const survey = Math.floor(Math.random() * 254) + 1;
    return prefix + survey;
}

// 尝试加载 Cookie
let globalCookie = '';
const cookiePath = path.resolve(__dirname, '../config/cookie.txt');
if (fs.existsSync(cookiePath)) {
    globalCookie = fs.readFileSync(cookiePath, 'utf-8').trim();
    if (globalCookie) {
        console.log(`🔑 [API 适配器] 已成功加载外部 Cookie`);
    }
}

// 固定本次运行的伪装 IP
const DEFAULT_REAL_IP = getRandomMainlandIP();
console.log(`🌐 [API 适配器] 已全局启用大陆 IP 伪装: ${DEFAULT_REAL_IP}`);

/**
 * 创建一个 Proxy 拦截所有的 API 调用
 */
const apiProxy = new Proxy(originalApi, {
    get(target, prop) {
        if (typeof target[prop] === 'function') {
            return (query = {}, ...args) => {
                // 1. 注入伪装 IP
                if (!query.realIP) {
                    query.realIP = DEFAULT_REAL_IP;
                }

                // 2. 注入全局 Cookie
                if (globalCookie && !query.cookie) {
                    query.cookie = globalCookie;
                }

                return target[prop](query, ...args);
            };
        }
        return target[prop];
    }
});

module.exports = apiProxy;
