import { createPinia } from 'pinia'
import { createApp } from 'vue'
import './style.css'
import './programming.css'
import './ui.css'
import App from './App.vue'

createApp(App).use(createPinia()).mount('#app')
