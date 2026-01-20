/**
 * 工厂多连接管理器 工厂mounted时创建连接 ，unmounted时断开连接
 * 用于管理工厂的多个 SSE 连接（控制、状态、指标）
 */

import { sseManager } from "./sse";
import { apiGet, apiPost, API_ROUTES, getApiUrl } from "./api";

const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

export class FactoryConnectionManager {
  constructor(factoryId) {
    this.factoryId = factoryId;
    this.connections = {
      control: null, // 控制连接
      state: null, // 状态连接
      metrics: null, // 指标连接
    };
    this.handlers = {
      onStateUpdate: null,
      onMetricsUpdate: null,
      onControlError: null,
    };
    this.isScenarioConnected = false;
  }

  /**
   * 初始化所有连接
   */
  async init(handlers = {}) {
    this.handlers = { ...this.handlers, ...handlers };

    try {
      // 检查是否连接到真实场景
      const scenarioStatus = await this.checkScenarioConnection();
      this.isScenarioConnected = scenarioStatus;

      console.log(`[Factory] 工厂 ${this.factoryId} 初始化`);
      console.log(
        `[Factory] 真实场景连接状态: ${this.isScenarioConnected ? "已连接" : "未连接"}`,
      );

      // 建立状态连接
      this.connectState();

      // 如果连接到真实场景，建立控制和指标连接
      if (this.isScenarioConnected) {
        this.connectControl();
        this.connectMetrics();
      }
    } catch (error) {
      console.error("[Factory] 初始化失败:", error);
      if (this.handlers.onControlError) {
        this.handlers.onControlError(error);
      }
    }
  }

  /**
   * 检查是否连接到真实场景
   */
  async checkScenarioConnection() {
    try {
      const response = await apiGet(API_ROUTES.SCENARIO_STATUS);
      return response?.connected || false;
    } catch (error) {
      console.warn("[Factory] 场景连接检查失败:", error);
      return false;
    }
  }

  /**
   * 连接到控制流
   * 用于: 上传配置、发送控制命令（播放、重置）、传送状态
   */
  connectControl() {
    if (!this.isScenarioConnected) {
      console.warn("[Factory] 未连接到真实场景，不建立控制连接");
      return;
    }

    const endpoint = `${API_BASE_URL}/stream/control`;

    this.connections.control = sseManager.connect(endpoint, {
      onMessage: (data) => {
        const message = typeof data === "string" ? JSON.parse(data) : data;
        console.log("[Control-Stream]", message);
      },
      onError: (error) => {
        console.error("[Control-Stream] 错误:", error);
        if (this.handlers.onControlError) {
          this.handlers.onControlError(error);
        }
      },
    });
    console.log(`[Factory] 控制连接已建立`);
  }

  /**
   * 连接到状态流
   * 用于: 传输实时状态数据（AGV位置、机器状态等）
   */
  connectState() {
    const endpoint = `${API_BASE_URL}/stream/state`;

    this.connections.state = sseManager.connect(endpoint, {
      onMessage: (data) => {
        const message = typeof data === "string" ? JSON.parse(data) : data;
        console.log("[State-Stream]", message);
        if (this.handlers.onStateUpdate) {
          this.handlers.onStateUpdate(message);
        }
      },
      onError: (error) => {
        console.error("[State-Stream] 错误:", error);
      },
    });
    console.log(`[Factory] 状态连接已建立`);
  }

  /**
   * 连接到指标流
   * 用于: 传输后端记录的指标数据（效率、吞吐量等）
   */
  connectMetrics() {
    if (!this.isScenarioConnected) {
      console.warn("[Factory] 未连接到真实场景，不建立指标连接");
      return;
    }

    const endpoint = `${API_BASE_URL}/stream/metrics`;

    this.connections.metrics = sseManager.connect(endpoint, {
      onMessage: (data) => {
        const message = typeof data === "string" ? JSON.parse(data) : data;
        console.log("[Metrics-Stream]", message);
        if (this.handlers.onMetricsUpdate) {
          this.handlers.onMetricsUpdate(message);
        }
      },
      onError: (error) => {
        console.error("[Metrics-Stream] 错误:", error);
      },
    });
    console.log(`[Factory] 指标连接已建立`);
  }

  /**
   * 上传配置文件到后端
   */
  async uploadConfig(configData) {
    if (!this.isScenarioConnected) {
      throw new Error("未连接到真实场景，无法上传配置");
    }

    try {
      const response = await apiPost(
        API_ROUTES.FACTORY_CONFIG_UPLOAD,
        configData,
        {
          params: { id: this.factoryId },
        },
      );
      console.log("[Factory] 配置上传成功", response);
      return response;
    } catch (error) {
      console.error("[Factory] 配置上传失败:", error);
      throw error;
    }
  }

  /**
   * 从后端下载配置模板
   */
  async downloadConfigTemplate() {
    try {
      const url = getApiUrl(API_ROUTES.FACTORY_CONFIG_DOWNLOAD, {
        id: this.factoryId,
      });
      console.log("[Factory] 下载配置模板地址:", url);
      return url;
    } catch (error) {
      console.error("[Factory] 获取配置模板失败:", error);
      throw error;
    }
  }

  /**
   * 执行控制命令（仅在连接真实场景时有效）
   */
  async executeControl(command, data = {}) {
    if (!this.isScenarioConnected) {
      throw new Error("未连接到真实场景，无法执行控制命令");
    }

    try {
      let route;
      switch (command) {
        case "play":
          route = API_ROUTES.FACTORY_CONTROL_PLAY;
          break;
        case "reset":
          route = API_ROUTES.FACTORY_CONTROL_RESET;
          break;
        default:
          throw new Error(`未知的控制命令: ${command}`);
      }

      const response = await apiPost(route, data, {
        params: { id: this.factoryId },
      });
      console.log(`[Factory] 控制命令 '${command}' 已发送`, response);
      return response;
    } catch (error) {
      console.error(`[Factory] 控制命令失败:`, error);
      throw error;
    }
  }

  /**
   * 发送状态更新到后端
   */
  async sendState(stateData) {
    try {
      const response = await apiPost(
        API_ROUTES.FACTORY_CONTROL_STATE,
        stateData,
        {
          params: { id: this.factoryId },
        },
      );
      return response;
    } catch (error) {
      console.error("[Factory] 状态发送失败:", error);
      throw error;
    }
  }

  /**
   * 断开所有连接
   */
  disconnect() {
    Object.values(this.connections).forEach((connectionId) => {
      if (connectionId) {
        sseManager.disconnect(connectionId);
      }
    });
    this.connections = {
      control: null,
      state: null,
      metrics: null,
    };
    console.log(`[Factory] 工厂 ${this.factoryId} 所有连接已断开`);
  }

  /**
   * 获取连接状态
   */
  getStatus() {
    return {
      control: this.connections.control ? "已连接" : "未连接",
      state: this.connections.state ? "已连接" : "未连接",
      metrics: this.connections.metrics ? "已连接" : "未连接",
      scenario: this.isScenarioConnected ? "已连接" : "未连接",
    };
  }
}

/**
 * 创建工厂连接管理器实例
 */
export function createFactoryConnectionManager(factoryId) {
  return new FactoryConnectionManager(factoryId);
}
