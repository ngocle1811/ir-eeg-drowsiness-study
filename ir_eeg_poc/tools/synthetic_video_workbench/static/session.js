/* Refresh a rejected page session before retrying, without reloading user input. */
(() => {
    let sessionRefresh = null;

    async function refreshSession() {
        if (!sessionRefresh) {
            sessionRefresh = (async () => {
                const response = await fetch('/api/session', {
                    cache: 'no-store',
                    credentials: 'same-origin'
                });
                if (!response.ok) {
                    throw Error('Chưa nối lại được phiên. Bản nhận xét đang nhập vẫn được giữ trên trang.');
                }
                const session = await response.json();
                if (typeof session.token !== 'string' || !session.token) {
                    throw Error('Chưa nhận được phiên mới. Bấm Lưu để thử lại.');
                }
                window.WB_TOKEN = session.token;
            })().finally(() => {
                sessionRefresh = null;
            });
        }
        return sessionRefresh;
    }

    window.workbenchFetch = async function (url, options = {}) {
        const initialToken = window.WB_TOKEN;
        const send = () => fetch(url, {
            ...options,
            cache: 'no-store',
            headers: {...options.headers, 'X-Workbench-Token': window.WB_TOKEN}
        });
        let response = await send();
        if (response.status !== 403) return response;

        const rejection = await response.clone().json().catch(() => null);
        if (rejection?.code !== 'stale_session') return response;

        // The server rejects this code before executing the requested action.
        if (window.WB_TOKEN === initialToken) await refreshSession();
        response = await send();
        return response;
    };
})();
