import { tool } from "@langchain/core/tools"
import { ChatOpenAI } from "@langchain/openai"
import fs from 'node:fs/promises'
import "dotenv/config"
import z from "zod"
import { HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages"
import { error } from "node:console"


const model = new ChatOpenAI({
    modelName: process.env.MODEL_NAME,
    apiKey: process.env.OPEN_API_KEY,
    temperature: 0, //ai的自由度，设置为0，严格按照指令做事
    configuration:{
        baseURL: process.env.OPEN_BASE_URL
    }
})

/**
 * 使用tool方法创建一个 tool
 */
const readFileTool = tool(async ({filePath}) => {
    const content = await fs.readFile(filePath, 'utf-8')
    console.log(` 【工具调用】read_file_${filePath} - 成功读取 ${content.length} 字节`)
    return `文件内容：\n${content}`
}, 
//工具的相关信息，给大模型读取
{
    name:'read_file',
    description:'用此工具来读取文件内容。当用户要求读取文件、查看代码、分析文件内容时，调用此工具。输入文件路径（可以是相对路径或者绝对路径）。',
    schema: z.object({
        filePath: z.string().describe('要读取的文件内容')
    })
})

const tools = [
    readFileTool
]

/**
 * 为大模型绑定自定义工具
 */
const modelWithTools = model.bindTools(tools)

/** 
 * 给模型的 message
 * 具体的消息有四种：
 * - SystemMessage：设置 AI 是谁，可以干什么，有什么能力，以及一些回答、行为的规范等
 * - HumanMessage：用户输入的信息AIMessage
 * - AIMessage：AI 的回复信息
 * - ToolMessage：调用工具的结果返回
 */
const messages = [
    new SystemMessage(`你是一个代码助手，可以使用工具读取文件并解释代码。
    
        工作流程：
        1. 用户要求读取文件时，立即调用read_file工具
        2. 等待工具返回文件内容
        3. 基于文件内容进行分析和解释

        可用工具：
        - read_file: 读取文件内容（使用此工具获取文件内容）
    `),
    new HumanMessage('请读取 src/tool-file-read.mjs 文件内容并解释代码')
];


/**开始调用大模型 */
let response = await modelWithTools.invoke(messages)
// console.log(response)

/**把response(其实是AIMessage 也放入messages对话记录数组中) */
messages.push(response)

/** 循环迭代调用工具 */
while(response.tool_calls && response.tool_calls.length > 0){
    console.log(`\n【检测到 ${response.tool_calls.length} 个工具调用】`);

    /** 执行所有 tool_calls */
    const  toolResult = await Promise.all(
        response.tool_calls.map(async (toolCall) => {
            const tool = tools.find(t => t.name === toolCall.name) //匹配对应工具
            if(!tool){
                return `错误，找不到工具 ${toolCall.name}`
            }

            console.log(`   【执行工具】 ${toolCall.name}${JSON.stringify(toolCall.args)}`)
            try{
                const result = await tool.invoke(toolCall.args)
                return result
            }catch{
                console.log(`错误：${error.message}`)
            }
        })
    )

    //将工具输出的结果添加到消息记录
    response.tool_calls.forEach((toolCall,index) => {
        messages.push(
            new ToolMessage({
                content: toolResult[index],
                tool_call_id: toolCall.id
            })
        )
    })

    //再次调用模型，传入工具结果
    response = await modelWithTools.invoke(messages)
    messages.push(response)
}

console.log(`\n【最终回复】`)
console.log(response.content)
